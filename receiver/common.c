/* common.c — 공통 도구 구현 */
#include "common.h"
#include "config.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <ctype.h>
#include <time.h>
#include <stdint.h>
#include <unistd.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#include <sys/wait.h>

atomic_int g_stop = 0;
volatile sig_atomic_t g_sigint = 0;
volatile int g_wake_fd = -1;

void wake_from_signal(void)
{
    int fd = g_wake_fd;
    if (fd < 0) return;
    int saved = errno;                  /* 시그널 핸들러 안 — errno 를 바꾸지 않게 */
    uint64_t one = 1;
    if (write(fd, &one, sizeof one) < 0) {}
    errno = saved;
}

int stopping(void) { return atomic_load(&g_stop) || g_sigint; }

double mono(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

void sleep_s(double s)
{
    if (s <= 0) return;
    struct timespec ts = {(time_t)s, (long)((s - (time_t)s) * 1e9)};
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
}

/* ======================= 로그 (비동기) =======================
 *
 *   [생산자: 로그를 남기는 모든 스레드]          [소비자: 로그 스레드 1개]
 *     ① 문자열 + 시각 만들기 (잠금 밖)
 *     ② 잠금 → 빈 칸에 복사 → 잠금 해제  ──▶  [링 버퍼 LOG_SLOTS칸]  ──▶  ① 잠금 → 몇 칸인지만 확인 → 해제
 *     ③ 로그 스레드 깨우고 바로 돌아감                                      ② 잠금 밖에서 묶어서 write()
 *                                                                          ③ 잠금 → 칸 반납 → 해제
 *   - 생산자는 출력 장치(터미널 · SSH · 저널)를 절대 기다리지 않음
 *   - 가득 차면 버리고 개수만 셈 (기다리면 동기 로그와 다를 게 없음)
 *   - 칸은 출력이 끝난 뒤에 반납 → 출력 중인 칸을 생산자가 덮어쓰지 않으므로 잠금 밖에서 읽어도 안전 */

typedef struct {
    unsigned short len;
    char text[LOG_LINE];
} LogSlot;

static struct {
    pthread_mutex_t m;              /* 큐 잠금 — 복사 · 개수 확인하는 순간만 잡음 */
    pthread_cond_t has_new;         /* 생산자 → 로그 스레드: 새 줄 있음 */
    pthread_cond_t drained;         /* 로그 스레드 → log_flush(): 출력 끝 */
    LogSlot slot[LOG_SLOTS];
    int head, count;                /* count = 아직 출력이 끝나지 않은 칸 (출력 중인 칸 포함) */
    unsigned long dropped;          /* 큐가 가득 차서 버린 줄 수 (로그 스레드가 알리고 0으로) */
    atomic_int async;               /* 1 = 로그 스레드 동작 중 */
} L = {.m = PTHREAD_MUTEX_INITIALIZER};

static pthread_mutex_t g_out = PTHREAD_MUTEX_INITIALIZER;   /* 동기 출력(로그 스레드 시작 전 · --sync-log) 전용 */

/* 표준 출력에 끝까지 씀 (도중에 끊겨도 나머지 이어서). 출력이 닫혔으면 버림 */
static void out_write(const char *p, size_t n)
{
    while (n > 0) {
        ssize_t w = write(STDOUT_FILENO, p, n);
        if (w > 0) { p += w; n -= (size_t)w; continue; }
        if (w < 0 && errno == EINTR) continue;
        if (w < 0 && errno == EAGAIN) {             /* 표준 출력이 non-blocking 인 경우 */
            struct pollfd pf = {STDOUT_FILENO, POLLOUT, 0};
            poll(&pf, 1, 100);
            continue;
        }
        return;                                     /* EPIPE, EIO 등 — 출력할 곳이 없음 */
    }
}

/* 완성된 한 줄을 출력 경로로 보냄 */
static void log_put(const char *text, size_t len)
{
    if (!atomic_load(&L.async)) {                   /* 동기: 예전 방식 그대로 */
        pthread_mutex_lock(&g_out);
        out_write(text, len);
        pthread_mutex_unlock(&g_out);
        return;
    }
    /* ---- Critical Section: 빈 칸에 복사만 ---- */
    pthread_mutex_lock(&L.m);
    if (L.count == LOG_SLOTS) {                     /* 가득 참 → 기다리지 않고 버림 */
        L.dropped++;
        pthread_mutex_unlock(&L.m);
        pthread_cond_signal(&L.has_new);
        return;
    }
    LogSlot *s = &L.slot[(L.head + L.count) % LOG_SLOTS];
    memcpy(s->text, text, len);
    s->len = (unsigned short)len;
    L.count++;
    pthread_mutex_unlock(&L.m);
    pthread_cond_signal(&L.has_new);                /* 깨우기는 잠금을 푼 뒤 (깨어난 로그 스레드가 바로 잠금을 잡을 수 있게) */
}

/* 한 줄 만들기 — 잠금 밖에서. stamp=1 이면 "[시:분:초] " + 내용 + 줄바꿈 */
static void log_vput(int stamp, const char *fmt, va_list ap)
{
    char line[LOG_LINE];
    size_t len = 0;
    if (stamp) {                                    /* 시각은 "일이 일어난 지금" 찍음 (출력할 때 찍으면 어긋남) */
        time_t t = time(NULL);
        struct tm tm;
        localtime_r(&t, &tm);
        len = strftime(line, sizeof line, "[%H:%M:%S] ", &tm);
    }
    size_t room = sizeof line - len - (stamp ? 1 : 0);   /* 시각이 붙는 줄은 끝에 줄바꿈 자리를 남김 */
    int n = vsnprintf(line + len, room, fmt, ap);
    if (n < 0) return;
    len += (size_t)n < room ? (size_t)n : room - 1;     /* 길면 들어간 만큼만 (잘림) */
    if (stamp) line[len++] = '\n';
    if (len) log_put(line, len);
}

void log_msg(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    log_vput(1, fmt, ap);
    va_end(ap);
}

void log_raw(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    log_vput(0, fmt, ap);
    va_end(ap);
}

/* 로그 스레드 (소비자) */
static void *log_loop(void *arg)
{
    (void)arg;
    static char batch[LOG_BATCH];                   /* 여러 줄을 모아 write() 한 번으로 */
    pthread_setname_np(pthread_self(), "piB-log");  /* top -H, ps -L 에서 보이는 이름 */
    if (LOG_CPU >= 0) {                             /* 개선 ⑨: 시스템 코어에 고정 */
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(LOG_CPU, &set);
        int er = pthread_setaffinity_np(pthread_self(), sizeof set, &set);
        if (er) log_msg("[로그][주의] CPU %d 고정 실패: %s", LOG_CPU, strerror(er));
    }
    for (;;) {
        /* ① 몇 칸 쌓였는지만 확인 (없으면 잠듦 — CPU 사용 없음) */
        pthread_mutex_lock(&L.m);
        while (L.count == 0 && L.dropped == 0)
            pthread_cond_wait(&L.has_new, &L.m);
        int start = L.head, n = L.count;
        unsigned long dropped = L.dropped;
        L.dropped = 0;
        pthread_mutex_unlock(&L.m);

        /* ② 출력 — 잠금 밖에서 (이 n칸은 반납 전이라 생산자가 덮어쓰지 않음) */
        size_t bl = 0;
        for (int k = 0; k < n; k++) {
            const LogSlot *s = &L.slot[(start + k) % LOG_SLOTS];
            if (bl + s->len > sizeof batch) { out_write(batch, bl); bl = 0; }
            memcpy(batch + bl, s->text, s->len);
            bl += s->len;
        }
        if (dropped) {                              /* 누락이 있었다는 사실은 남김 */
            char ts[16], note[128];
            time_t t = time(NULL);
            struct tm tm;
            localtime_r(&t, &tm);
            strftime(ts, sizeof ts, "%H:%M:%S", &tm);
            int m = snprintf(note, sizeof note, "[%s] [로그][주의] 출력이 밀려 로그 %lu줄 누락 (큐 %d칸 가득 참)\n",
                             ts, dropped, LOG_SLOTS);
            if (m > 0) {
                size_t ml = (size_t)m < sizeof note ? (size_t)m : sizeof note - 1;
                if (bl + ml > sizeof batch) { out_write(batch, bl); bl = 0; }
                memcpy(batch + bl, note, ml);
                bl += ml;
            }
        }
        if (bl) out_write(batch, bl);

        /* ③ 칸 반납 + log_flush() 로 기다리는 쪽 깨우기 */
        pthread_mutex_lock(&L.m);
        L.head = (L.head + n) % LOG_SLOTS;
        L.count -= n;
        pthread_mutex_unlock(&L.m);
        pthread_cond_broadcast(&L.drained);
    }
    return NULL;
}

void log_start(int sync_mode)
{
    if (sync_mode || atomic_load(&L.async)) return;     /* 동기 모드 유지 / 이미 시작됨 */
    pthread_cond_init(&L.has_new, NULL);
    cond_init_mono(&L.drained);
    pthread_t th;
    if (pthread_create(&th, NULL, log_loop, NULL) != 0) {
        log_msg("[로그][주의] 로그 스레드 생성 실패 — 동기 출력으로 동작");
        return;
    }
    pthread_detach(th);
    atomic_store(&L.async, 1);                          /* 이후 log_msg 는 큐로 */
}

int log_flush(double timeout)
{
    if (!atomic_load(&L.async)) return 1;               /* 동기 출력은 이미 다 나감 */
    struct timespec dl = deadline_after(timeout);
    pthread_mutex_lock(&L.m);
    while ((L.count || L.dropped) && pthread_cond_timedwait(&L.drained, &L.m, &dl) != ETIMEDOUT) {}
    int done = !L.count && !L.dropped;
    pthread_mutex_unlock(&L.m);
    return done;
}

char *strip(char *s)
{
    while (*s && isspace((unsigned char)*s)) s++;
    char *e = s + strlen(s);
    while (e > s && isspace((unsigned char)e[-1])) *--e = '\0';
    return s;
}

void start_thread(void *(*fn)(void *), void *arg)
{
    pthread_t th;
    if (pthread_create(&th, NULL, fn, arg) == 0)
        pthread_detach(th);
    else
        log_msg("[오류] 스레드 생성 실패");
}

/* ---------------- 조건 변수 공통 도구 ---------------- */
/* 시스템 시간이 바뀌어도(NTP 등) 영향 없도록 단조 시계 기준 조건 변수 */
void cond_init_mono(pthread_cond_t *c)
{
    pthread_condattr_t a;
    pthread_condattr_init(&a);
    pthread_condattr_setclock(&a, CLOCK_MONOTONIC);
    pthread_cond_init(c, &a);
    pthread_condattr_destroy(&a);
}

/* 지금부터 timeout 초 뒤의 시각 (pthread_cond_timedwait 용) */
struct timespec deadline_after(double timeout)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    long ns = ts.tv_nsec + (long)((timeout - (long)timeout) * 1e9);
    ts.tv_sec += (time_t)timeout + ns / 1000000000L;
    ts.tv_nsec = ns % 1000000000L;
    return ts;
}

/* ---------------- Event ---------------- */
void ev_init(Event *e)
{
    cond_init_mono(&e->c);
    pthread_mutex_init(&e->m, NULL);
    e->flag = 0;
}

void ev_set(Event *e)   { pthread_mutex_lock(&e->m); e->flag = 1; pthread_cond_broadcast(&e->c); pthread_mutex_unlock(&e->m); }
void ev_clear(Event *e) { pthread_mutex_lock(&e->m); e->flag = 0; pthread_mutex_unlock(&e->m); }

int ev_wait(Event *e, double timeout)
{
    struct timespec ts = deadline_after(timeout);
    pthread_mutex_lock(&e->m);
    while (!e->flag)
        if (pthread_cond_timedwait(&e->c, &e->m, &ts) == ETIMEDOUT) break;
    int r = e->flag;
    pthread_mutex_unlock(&e->m);
    return r;
}

/* ---------------- 이벤트 큐 ---------------- */
void evq_init(EvQueue *q)
{
    pthread_mutex_init(&q->m, NULL);
    cond_init_mono(&q->c);
    q->head = q->count = 0;
    q->efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (q->efd < 0) log_msg("[이벤트][주의] eventfd 생성 실패: %s", strerror(errno));
}

int evq_fd(EvQueue *q) { return q->efd; }

void evq_clear_fd(EvQueue *q)
{
    uint64_t v;
    if (q->efd >= 0 && read(q->efd, &v, sizeof v) < 0) {}   /* 비어 있으면 EAGAIN — 무시 */
}

int evq_push(EvQueue *q, int type, const char *src, const char *arg)
{
    if (!src) src = "?";
    pthread_mutex_lock(&q->m);
    if (q->count == EVQ_CAP) {
        pthread_mutex_unlock(&q->m);
        log_msg("[이벤트][주의] 큐가 가득 참 — %s 이벤트(%d) 버림", src, type);
        return 0;
    }
    EvMsg *e = &q->buf[(q->head + q->count) % EVQ_CAP];
    e->type = type;
    e->src = src;
    snprintf(e->arg, sizeof e->arg, "%s", arg ? arg : "");
    q->count++;
    pthread_cond_signal(&q->c);             /* evq_pop() 으로 기다리는 쪽 깨우기 */
    pthread_mutex_unlock(&q->m);
    if (q->efd >= 0) {                      /* epoll 로 기다리는 쪽 깨우기 */
        uint64_t one = 1;
        if (write(q->efd, &one, sizeof one) < 0) {}
    }
    return 1;
}

int evq_pop(EvQueue *q, EvMsg *out, double timeout)
{
    struct timespec dl = deadline_after(timeout > 0 ? timeout : 0);
    pthread_mutex_lock(&q->m);
    while (q->count == 0 && timeout > 0)
        if (pthread_cond_timedwait(&q->c, &q->m, &dl) == ETIMEDOUT) break;
    int got = q->count > 0;
    if (got) {                              /* 먼저 들어온 것부터 (FIFO) */
        *out = q->buf[q->head];
        q->head = (q->head + 1) % EVQ_CAP;
        q->count--;
    }
    pthread_mutex_unlock(&q->m);
    return got;
}

/* ---------------- 외부 프로그램 실행 ---------------- */
/* 성공 시 pid, 실패 시 -1 (errno 설정). out/err 가 -1 이면 /dev/null */
pid_t spawn(char *const argv[], int out_fd, int err_fd, int new_session)
{
    int ep[2];
    if (pipe2(ep, O_CLOEXEC) < 0) return -1;
    pid_t pid = fork();
    if (pid < 0) { close(ep[0]); close(ep[1]); return -1; }
    if (pid == 0) {
        if (new_session) setsid();          /* Ctrl+C가 arecord까지 죽이지 않게 */
        signal(SIGINT, SIG_DFL);
        signal(SIGPIPE, SIG_DFL);
        int dn = open("/dev/null", O_RDWR);
        dup2(dn, 0);
        dup2(out_fd >= 0 ? out_fd : dn, 1);
        dup2(err_fd >= 0 ? err_fd : dn, 2);
        execvp(argv[0], argv);
        int er = errno;
        if (write(ep[1], &er, sizeof er) < 0) {}
        _exit(127);
    }
    close(ep[1]);
    int er = 0;
    ssize_t n;
    while ((n = read(ep[0], &er, sizeof er)) < 0 && errno == EINTR) {}
    close(ep[0]);
    if (n > 0) {                             /* exec 실패 (프로그램 없음 등) */
        waitpid(pid, NULL, 0);
        errno = er;
        return -1;
    }
    return pid;
}

/* 실행 후 표준출력을 buf 로 받음 (timeout 초 넘으면 강제 종료). 종료코드 또는 -1 */
int run_capture(char *const argv[], char *buf, size_t size, double timeout)
{
    int p[2];
    if (pipe2(p, O_CLOEXEC) < 0) return -1;
    pid_t pid = spawn(argv, p[1], -1, 0);
    close(p[1]);
    if (pid < 0) { close(p[0]); return -1; }
    size_t len = 0;
    double t0 = mono();
    for (;;) {
        double left = timeout - (mono() - t0);
        if (left <= 0) { kill(pid, SIGKILL); break; }
        struct pollfd pf = {p[0], POLLIN, 0};
        int r = poll(&pf, 1, (int)(left * 1000) + 1);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) continue;
        char tmp[1024];
        ssize_t n = read(p[0], tmp, sizeof tmp);
        if (n <= 0) break;
        if (buf && len + 1 < size) {
            size_t c = (size_t)n < size - 1 - len ? (size_t)n : size - 1 - len;
            memcpy(buf + len, tmp, c);
            len += c;
        }
    }
    if (buf && size) buf[len] = '\0';
    close(p[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

int pidfd_of(pid_t pid)
{
#ifdef SYS_pidfd_open
    return (int)syscall(SYS_pidfd_open, pid, 0);
#else
    (void)pid;
    errno = ENOSYS;
    return -1;
#endif
}

int proc_running(Proc *p)
{
    if (!p || p->pid <= 0 || p->done) return 0;
    int st;
    pid_t r = waitpid(p->pid, &st, WNOHANG);
    if (r == 0) return 1;
    p->done = 1;
    return 0;
}

void proc_terminate(Proc *p)
{
    if (proc_running(p)) {
        kill(p->pid, SIGTERM);
        waitpid(p->pid, NULL, 0);
        p->done = 1;
    }
}