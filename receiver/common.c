/* common.c — 공통 도구 구현 */
#include "common.h"
#include "config.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sched.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <time.h>
#include <stdint.h>
#include <unistd.h>
#include <sys/eventfd.h>
#include <sys/resource.h>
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
} L;                                /* L.m 은 log_start() 에서 우선순위 상속 mutex 로 초기화 (그 전엔 쓰지 않음) */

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

/* 로그 스레드 (소비자) — 이름 · 코어 · nice 는 start_task(TASK_LOG) 가 작업 표대로 설정 */
static void *log_loop(void *arg)
{
    (void)arg;
    static char batch[LOG_BATCH];                   /* 여러 줄을 모아 write() 한 번으로 */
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
    mutex_init_pi(&L.m);                                /* 실시간 스레드(노크 등)와 로그 스레드(nice 10)가 같이 씀 */
    pthread_cond_init(&L.has_new, NULL);
    cond_init_mono(&L.drained);
    if (!start_task(log_loop, NULL, TASK_LOG)) {
        log_msg("[로그][주의] 로그 스레드 생성 실패 — 동기 출력으로 동작");
        return;
    }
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

/* ======================= 작업 배치 (개선 ⑧ 우선순위 + ⑨ CPU 코어 분리) =======================
 *
 *   작업 표(config.h TASKS) ──▶ task_apply_self()  : 지금 스레드를 표대로 (이름 → 코어 → FIFO 또는 nice)
 *                          ├─▶ start_task()       : 새 스레드가 시작하자마자 task_apply_self()
 *                          └─▶ spawn_task()       : fork 직후 자식에서 설정 → exec
 *
 *   - 실시간(FIFO) 스레드에는 SCHED_RESET_ON_FORK 를 같이 켬
 *     → 이 스레드가 만드는 스레드 · 자식 프로세스는 실시간 우선순위를 물려받지 않고 일반으로 시작
 *   - "느려도 멈추지 않게": 없는 코어 / 권한 없음 → 경고만 남기고 그 설정 없이 계속 동작 */

static atomic_int g_task_on;                /* 1 = 배치 켬 (--no-rt 이면 0) */
static cpu_set_t g_cpus;                    /* 시작할 때 이 프로그램이 쓸 수 있던 코어 */
static int g_can_rt = 1, g_can_nice = 1;    /* 권한 시험 결과 (task_init 에서 한 번) */
static atomic_int g_warned_rt, g_warned_nice, g_logged_child[TASK_COUNT];

static const char *const PERM_HINT = "root 로 실행하거나 'sudo setcap cap_sys_nice+ep piB_main'";

void task_init(int enabled)
{
    CPU_ZERO(&g_cpus);
    if (sched_getaffinity(0, sizeof g_cpus, &g_cpus) < 0)      /* main 스레드를 고정하기 "전"에 읽어야 함 */
        for (int i = 0; i < CPU_SETSIZE; i++) CPU_SET(i, &g_cpus);
    atomic_store(&g_task_on, enabled);
    if (!enabled) {
        log_msg("[작업] --no-rt: 코어 고정 · 우선순위 설정을 끔 (모든 작업 일반 스케줄링, 이름만 붙임)");
        return;
    }
    log_msg("[작업] 코어 %d개 사용 가능 — 작업 표(config.h TASKS)대로 코어 · 우선순위 배치", CPU_COUNT(&g_cpus));

    /* 권한 시험: 실제로 한 번 바꿔 보고 바로 되돌림 (낮추는 쪽은 권한 없이 됨)
     * → 자식 프로세스(로그를 못 남김)의 결과까지 로그에 정확히 적을 수 있음 */
    struct sched_param rt1 = {.sched_priority = 1}, zero = {.sched_priority = 0};
    g_can_rt = sched_setscheduler(0, SCHED_FIFO, &rt1) == 0;
    if (g_can_rt) sched_setscheduler(0, SCHED_OTHER, &zero);
    id_t tid = (id_t)syscall(SYS_gettid);
    errno = 0;
    int old = getpriority(PRIO_PROCESS, tid);
    if (errno) old = 0;
    g_can_nice = setpriority(PRIO_PROCESS, tid, old - 1) == 0;
    if (g_can_nice) setpriority(PRIO_PROCESS, tid, old);
    if (!g_can_rt || !g_can_nice) {
        log_msg("[작업][주의] 권한 없음 — %s%s%s 를 줄 수 없음. %s. 지금은 그 설정 없이 동작",
                g_can_rt ? "" : "실시간 우선순위(FIFO)", !g_can_rt && !g_can_nice ? " · " : "",
                g_can_nice ? "" : "음수 nice", PERM_HINT);
        atomic_store(&g_warned_rt, 1);               /* 같은 경고를 스레드마다 반복하지 않음 */
        atomic_store(&g_warned_nice, 1);
    }
}

void task_apply_self(int task)
{
    if (task < 0 || task >= TASK_COUNT) return;
    const TaskConf *t = &TASKS[task];
    if (task != TASK_ORCH)                                  /* main 스레드 이름 = 프로세스 이름 (pgrep piB_main 용) → 그대로 */
        pthread_setname_np(pthread_self(), t->name);
    if (!atomic_load(&g_task_on)) return;

    /* ① 코어 — 어디서 돌지 */
    char where[48];
    if (t->cpu < 0) {
        snprintf(where, sizeof where, "코어 고정 안 함");
    } else if (t->cpu >= CPU_SETSIZE || !CPU_ISSET(t->cpu, &g_cpus)) {
        snprintf(where, sizeof where, "CPU%d 없음 — 고정 안 함", t->cpu);
    } else {
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(t->cpu, &one);
        int er = pthread_setaffinity_np(pthread_self(), sizeof one, &one);
        if (er) snprintf(where, sizeof where, "CPU%d 고정 실패(%s)", t->cpu, strerror(er));
        else snprintf(where, sizeof where, "CPU%d", t->cpu);
    }

    /* ② 우선순위 — 같은 코어 안에서 누가 먼저 */
    char how[64];
    if (t->rt > 0) {
        struct sched_param sp = {.sched_priority = t->rt};
        if (sched_setscheduler(0, SCHED_FIFO | SCHED_RESET_ON_FORK, &sp) == 0) {   /* pid 0 = 부른 스레드만 */
            snprintf(how, sizeof how, "FIFO %d", t->rt);
        } else {
            int er = errno;
            snprintf(how, sizeof how, "일반 (FIFO %d %s)", t->rt, er == EPERM ? "권한 없음" : "실패");
            if (!atomic_exchange(&g_warned_rt, 1))
                log_msg("[작업][주의] 실시간 우선순위를 줄 수 없음 (%s) — %s. 지금은 일반 스케줄링으로 동작",
                        strerror(er), PERM_HINT);
        }
    } else {
        if (setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), t->nice) == 0) {  /* 리눅스: 스레드 단위 nice */
            snprintf(how, sizeof how, "일반, nice %d", t->nice);
        } else {
            int er = errno;
            snprintf(how, sizeof how, "일반, nice 0 (nice %d %s)", t->nice,
                     er == EPERM || er == EACCES ? "권한 없음" : "실패");
            if (!atomic_exchange(&g_warned_nice, 1))
                log_msg("[작업][주의] 음수 nice 를 줄 수 없음 (%s) — %s", strerror(er), PERM_HINT);
        }
    }
    log_msg("[작업] %-12s → %s, %s", t->name, where, how);
}

typedef struct {
    void *(*fn)(void *);
    void *arg;
    int task;
} TaskStart;

static void *task_trampoline(void *p)
{
    TaskStart s = *(TaskStart *)p;
    free(p);
    task_apply_self(s.task);                /* 실제 일을 시작하기 전에 자기 자신을 배치 */
    return s.fn(s.arg);
}

int start_task(void *(*fn)(void *), void *arg, int task)
{
    TaskStart *s = malloc(sizeof *s);
    if (!s) { log_msg("[오류] 스레드 생성 실패 (메모리)"); return 0; }
    *s = (TaskStart){fn, arg, task};
    pthread_t th;
    if (pthread_create(&th, NULL, task_trampoline, s) != 0) {
        free(s);
        log_msg("[오류] 스레드 생성 실패");
        return 0;
    }
    pthread_detach(th);
    return 1;
}

void start_thread(void *(*fn)(void *), void *arg) { start_task(fn, arg, TASK_NONE); }

/* 자식 프로세스 배치 — 값은 fork "전"에 부모가 계산 (자식에서는 로그 · malloc 금지: 다른 스레드가 쥔 잠금과 엉킴) */
typedef struct {
    int on, has_cpu, nice;
    cpu_set_t cpus;
} ChildSched;

static ChildSched child_sched_prepare(int task)
{
    ChildSched c;
    memset(&c, 0, sizeof c);
    if (task < 0 || task >= TASK_COUNT || !atomic_load(&g_task_on)) return c;
    const TaskConf *t = &TASKS[task];
    c.on = 1;
    c.nice = (t->nice < 0 && !g_can_nice) ? 0 : t->nice;   /* 권한이 없으면 음수 nice 는 시도하지 않음 */
    if (t->cpu >= 0 && t->cpu < CPU_SETSIZE && CPU_ISSET(t->cpu, &g_cpus)) {
        CPU_ZERO(&c.cpus);
        CPU_SET(t->cpu, &c.cpus);
        c.has_cpu = 1;
    }
    if (!atomic_exchange(&g_logged_child[task], 1)) {       /* aplay 는 위험 감지 때마다 뜨므로 처음 한 번만 */
        char where[32], how[48];
        if (c.has_cpu) snprintf(where, sizeof where, "CPU%d", t->cpu);
        else snprintf(where, sizeof where, "CPU%d 없음 — 고정 안 함", t->cpu);
        if (c.nice == t->nice) snprintf(how, sizeof how, "일반, nice %d", t->nice);
        else snprintf(how, sizeof how, "일반, nice 0 (nice %d 권한 없음)", t->nice);
        log_msg("[작업] %-12s → %s, %s (외부 프로그램)", t->name, where, how);
    }
    return c;
}

/* fork 직후 자식에서 — 시스템 콜만 (실패해도 exec 는 그대로 진행) */
static void child_sched_apply(const ChildSched *c)
{
    if (!c->on) return;
    struct sched_param sp = {.sched_priority = 0};
    sched_setscheduler(0, SCHED_OTHER, &sp);       /* 부모가 실시간이어도 자식은 일반 (낮추는 건 권한 필요 없음) */
    if (c->has_cpu) sched_setaffinity(0, sizeof c->cpus, &c->cpus);   /* 코어는 exec 뒤에도 유지됨 */
    setpriority(PRIO_PROCESS, 0, c->nice);         /* 음수 nice 는 권한 필요 */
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

/* 우선순위 상속(Priority Inheritance) mutex
 * 일반 스레드(예: 로그 nice 10)가 잠금을 쥔 사이 실시간 스레드(예: 노크 FIFO 35)가 같은 잠금을 기다리면,
 * 커널이 쥔 쪽을 잠시 기다리는 쪽 우선순위로 올려 빨리 놓게 함 → 우선순위 역전 방지
 * (개선 ⑥ · ⑦ 로 잠금 구간 자체가 짧아 위험은 작지만, 남은 틈까지 막음) */
void mutex_init_pi(pthread_mutex_t *m)
{
    pthread_mutexattr_t a;
    pthread_mutexattr_init(&a);
    pthread_mutexattr_setprotocol(&a, PTHREAD_PRIO_INHERIT);
    pthread_mutex_init(m, &a);
    pthread_mutexattr_destroy(&a);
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
    mutex_init_pi(&q->m);                   /* 넣는 쪽: 노크 · 마이크 · ESP · UDP(실시간) + 키보드(일반) */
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
/* task 가 TASK_NONE 이 아니면 작업 표대로 자식의 코어 · nice 를 정함
 * (정하지 않으면 자식은 fork 를 부른 스레드의 코어를 물려받음 — 예: orchestrator 가 띄운 aplay 는 CPU 1) */
pid_t spawn_task(char *const argv[], int out_fd, int err_fd, int new_session, int task)
{
    ChildSched cs = child_sched_prepare(task);   /* 계산 · 로그는 fork 전에 부모에서 */
    int ep[2];
    if (pipe2(ep, O_CLOEXEC) < 0) return -1;
    pid_t pid = fork();
    if (pid < 0) { close(ep[0]); close(ep[1]); return -1; }
    if (pid == 0) {
        if (new_session) setsid();          /* Ctrl+C가 arecord까지 죽이지 않게 */
        signal(SIGINT, SIG_DFL);
        signal(SIGPIPE, SIG_DFL);
        child_sched_apply(&cs);             /* exec 전에 자식 자신을 배치 (코어 · nice 는 exec 뒤에도 유지) */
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

pid_t spawn(char *const argv[], int out_fd, int err_fd, int new_session)
{
    return spawn_task(argv, out_fd, err_fd, new_session, TASK_NONE);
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