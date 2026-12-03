/*
 * piB 통합 프로그램 (C 버전 v2) — 엘리베이터 안전감지 (하드웨어 종합)
 * piB_main.py 와 같은 동작을 C로 옮긴 것
 * 개선 범위: 4) epoll/eventfd, 5) timerfd/monotonic/PCM 블록, 6) Critical Section 최소화
 *
 * 흐름:
 *   [평소]  ESP32 엘리베이터는 자체 코드대로 층 버튼에 따라 동작 (piB는 출력만 읽으며 현재 층 추적)
 *           piB 터미널에 1~5, u, d, s, r, l, f, c 를 치면 ESP32로 그대로 전달
 *   [piA→1] UDP로 '1' 수신 (0→1로 바뀌는 순간 1회만 반응)
 *           → LCD "Danger detected?" 표시 + 스피커로 안내 음성(voice_ko.wav) 재생 시작
 *             (음성 파일이 없을 때만 대신 삐- 3번)
 *           → 음성이 나오는 동안부터 바로 감지: 큰 소리(마이크) 또는 진동센서 2번
 *             확인되면 음성을 즉시 끊고 w 전송 / 음성이 끝난 뒤 3초까지 기다림
 *   [확인됨] ESP32에 'w' 전송 (응답 없으면 재전송) + LCD "<층>F DANGER!" 표시
 *   [미확인] 음성 끝나고 3초 지나면 평상시로 복귀
 *   [해제]  piB 터미널에 e 입력 → ESP32에 'e' 전송 + 평상시로 복귀
 *
 * 배선 (BCM GPIO 번호):
 *   SW-420 DO : 16 (물리 핀 36)
 *   LCD RS 17, E 27, D4 22, D5 23, D6 24, D7 25   (LCD RW 핀은 GND에 연결)
 *
 * 빌드 (라즈베리파이에서, 추가 라이브러리 필요 없음):
 *   gcc -O2 -Wall -o piB_main piB_main.c -lpthread -lm
 *
 * 사용법:
 *   ./piB_main                 # 실행
 *   ./piB_main --calibrate     # 처음 한 번: 안내 음성 중 마이크 기준 자동 측정/저장
 *   ./piB_main --test          # 센서 점검 모드 (LCD, 스피커, 마이크 음량, 진동 감지)
 *   ./piB_main --no-esp        # ESP32 없이 실행 (흐름만 테스트)
 *   ./piB_main --mic-device plughw:2,0 --esp-port /dev/ttyUSB1   # 장치 직접 지정
 *
 * v2 변경 (자세한 비교는 PIB_V2_CHANGES.md):
 *   [개선 1] 상태 변경 단일화 — 상태는 메인 스레드의 fsm_set() 만 바꿈, 다른 스레드는 이벤트 큐로 알림
 *   [개선 2] LCD 비동기 처리 — 전용 LCD 스레드 + 크기 1 큐 (lcd_show 는 바로 돌아옴)
 *   [개선 3] ESP32 통신 개선 — 보내기 큐 + 쓰기 전용 스레드, 긴급 명령 우선, 뮤텍스 분리, 카운터 방식 ACK
 *   [개선 4] epoll/eventfd — 확인 루프는 센서·이벤트·타이머·재생 종료(pidfd)가 올 때만 깨어남
 *   [개선 5] timerfd/monotonic/PCM 블록 — 절대시각 타이머, 놓친 마이크 블록 없이 판정, GPIO edge 시각 사용
 *   [개선 6] Critical Section 최소화 — FD close·쓰기·로그는 Lock 밖 (쓰기는 FD 복제본 사용)
 *
 * 병합 메모: 1~3(v2)과 4~6 브랜치를 합친 버전. 구조는 v2(이벤트 큐/FSM/보내기 큐)를 기준으로
 *   4~6의 내용을 그 위에 적용함. 4~6 브랜치의 직접 write/ev_set 방식과 'w' 중복 전송은 버림.
 *
 * 구현 메모:
 *   GPIO  : 리눅스 GPIO 문자 장치(/dev/gpiochip*)를 직접 사용 (gpiozero 대신, 라이브러리 불필요)
 *   시리얼 : termios 로 115200bps 설정 (pyserial 대신)
 *   마이크/스피커 : Python 버전과 똑같이 arecord / aplay / amixer 를 실행해서 사용
 */

#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <glob.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/ioctl.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/timerfd.h>
#include <sys/syscall.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <linux/gpio.h>

/* ---------------- 설정 ---------------- */
#define PIN_VIB 16                  /* SW-420 DO (BCM GPIO 16 = 물리 핀 36) */
#define PIN_LCD_RS 17
#define PIN_LCD_E  27
static const int PIN_LCD_D[4] = {22, 23, 24, 25};   /* D4, D5, D6, D7 */
#define UDP_PORT 5005
#define CONFIRM_WINDOW 3.0          /* 안내 음성이 끝난 뒤 추가로 기다리는 시간(초) */
#define KNOCKS_NEEDED 2             /* 필요한 진동 횟수 */
/* --- 노크 디바운스 (값을 바꿔가며 --test 로 튜닝) --- */
#define KNOCK_GAP 0.12              /* 이 시간 동안 펄스가 없으면 노크 1번이 끝난 것으로 봄 */
#define KNOCK_MIN_PULSES 1          /* 한 노크에 필요한 최소 펄스 수 */
#define KNOCK_MAX_LEN 1.5           /* 떨림이 이보다 길면 지속 진동(모터 등)으로 무시 */
#define KNOCK_MIN_INTERVAL 0.15     /* 노크 사이 최소 간격 */
#define KNOCK_PAIR_WINDOW 4.0       /* 두 번의 노크가 이 시간 안에 있어야 '두 번 침'으로 인정 */
#define LOUD_HOLD 0.2               /* 큰 소리가 이 시간 이상 이어져야 인정 */
#define BEEP_WAV "/tmp/piB_beep.wav"
#define SPEAKER_CARD "UACDemoV10"   /* USB 스피커 이름 (aplay -l 의 card 이름) */
#define MIC_DB (-43.0)              /* 큰 소리 기준(dBFS) — 음성이 안 나올 때 */
#define MIC_DB_VOICE_DEFAULT (-20.0)/* 안내 음성이 나오는 동안의 기준 (--calibrate 로 보정 가능) */
#define VOICE_TAIL 0.2              /* 음성이 끝난 직후 잔향 구간(초) */
#define SPEAKER_VOLUME 80           /* 스피커 볼륨(%) — 높이면 USB 전원 부족으로 ESP32까지 끊길 수 있음 */

/* ---------------- 공통 도구 ---------------- */
static atomic_int g_stop = 0;                 /* 종료 신호 — 모든 스레드가 보고 조용히 끝남 */
static volatile sig_atomic_t g_sigint = 0;    /* Ctrl+C */
static pthread_mutex_t g_out = PTHREAD_MUTEX_INITIALIZER;
static char g_calib_file[PATH_MAX + 32];
/* [4] 실행 중 유지되는 센서 알림 FD. 신호 처리기에서도 write만 수행한다. */
static volatile sig_atomic_t g_sensor_fd = -1;

static int stopping(void) { return atomic_load(&g_stop) || g_sigint; }

static double mono(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

/* [4,5] Linux FD 이벤트 및 절대 시각 one-shot 타이머. */
static void fd_notify(int fd)
{
    if (fd < 0) return;
    int saved = errno;
    uint64_t one = 1;
    ssize_t n;
    do { n = write(fd, &one, sizeof one); } while (n < 0 && errno == EINTR);
    /* EAGAIN: 이미 읽을 이벤트가 있으므로 추가 wake-up이 필요 없다. */
    errno = saved;
}

static void fd_drain(int fd)
{
    uint64_t n;
    ssize_t r;
    do { r = read(fd, &n, sizeof n); } while (r < 0 && errno == EINTR);
    /* eventfd(일반 모드)/timerfd는 한 번 읽으면 누적 카운터를 소비한다. */
}

static int ep_add(int ep, int fd, uint32_t tag)
{
    struct epoll_event ev = {.events = EPOLLIN, .data.u32 = tag};
    return epoll_ctl(ep, EPOLL_CTL_ADD, fd, &ev);
}

static int timer_at(int fd, double deadline)
{
    struct itimerspec it = {0};
    if (deadline > 0) {
        it.it_value.tv_sec = (time_t)deadline;
        it.it_value.tv_nsec = (long)((deadline - it.it_value.tv_sec) * 1e9);
    }
    /* deadline=0은 disarm. 시스템 시각 변경의 영향을 받지 않는다. */
    return timerfd_settime(fd, TFD_TIMER_ABSTIME, &it, NULL);
}

/* Linux 5.3+에서 자식 종료도 epoll로 감시. 미지원 시 호출부에서 대체. */
static int child_fd(pid_t pid)
{
#ifdef SYS_pidfd_open
    return pid > 0 ? (int)syscall(SYS_pidfd_open, pid, 0) : -1;
#else
    (void)pid;
    errno = ENOSYS;
    return -1;
#endif
}

static void sleep_s(double s)
{
    if (s <= 0) return;
    struct timespec ts = {(time_t)s, (long)((s - (time_t)s) * 1e9)};
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
}

static void log_msg(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void log_msg(const char *fmt, ...)
{
    char msg[2048], ts[16];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    time_t t = time(NULL);
    struct tm tm;
    localtime_r(&t, &tm);
    strftime(ts, sizeof ts, "%H:%M:%S", &tm);
    pthread_mutex_lock(&g_out);
    printf("[%s] %s\n", ts, msg);
    fflush(stdout);
    pthread_mutex_unlock(&g_out);
}

static char *strip(char *s)
{
    while (*s && isspace((unsigned char)*s)) s++;
    char *e = s + strlen(s);
    while (e > s && isspace((unsigned char)e[-1])) *--e = '\0';
    return s;
}

static int start_thread(void *(*fn)(void *), void *arg)
{
    pthread_t th;
    if (pthread_create(&th, NULL, fn, arg) == 0) {
        pthread_detach(th);
        return 1;
    }
    log_msg("[오류] 스레드 생성 실패");
    return 0;
}

/* 조건 변수를 CLOCK_MONOTONIC 기준으로 만듦 (시스템 시각이 바뀌어도 대기 시간이 틀어지지 않게) */
static void cond_init_mono(pthread_cond_t *c)
{
    pthread_condattr_t a;
    pthread_condattr_init(&a);
    pthread_condattr_setclock(&a, CLOCK_MONOTONIC);
    pthread_cond_init(c, &a);
    pthread_condattr_destroy(&a);
}

/* 지금부터 timeout 초 뒤의 절대 시각 (pthread_cond_timedwait 용) */
static struct timespec deadline_after(double timeout)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    long ns = ts.tv_nsec + (long)((timeout - (long)timeout) * 1e9);
    ts.tv_sec += (time_t)timeout + ns / 1000000000L;
    ts.tv_nsec = ns % 1000000000L;
    return ts;
}

/* ---------------- 이벤트 큐 (다른 스레드 → 메인 스레드) ----------------
 * [개선 1] 상태(IDLE/ALERT/EMERGENCY)는 메인 스레드만 바꾼다.
 * UDP·키보드 스레드는 상태를 직접 건드리지 않고 "이런 일이 있었다"는 이벤트만 큐에 넣는다.
 * → 여러 스레드가 동시에 상태를 바꾸다 꼬이는 경쟁 조건(race condition)이 구조적으로 생길 수 없음 */
enum { EV_DANGER, EV_CLEAR, EV_QUIT };
typedef struct {
    int type;
    char src[24];               /* 어디서 왔는지 (로그용) */
} Ev;

#define EVQ_CAP 32
typedef struct {
    pthread_mutex_t m;
    pthread_cond_t c;
    Ev buf[EVQ_CAP];            /* 원형 버퍼 */
    int head, n;
} EvQueue;

static void evq_init(EvQueue *q)
{
    pthread_mutex_init(&q->m, NULL);
    cond_init_mono(&q->c);
    q->head = q->n = 0;
}

static void evq_push(EvQueue *q, int type, const char *src)
{
    pthread_mutex_lock(&q->m);
    if (q->n == EVQ_CAP) {      /* 가득 차면 가장 오래된 것을 버림 (거의 일어나지 않음) */
        q->head = (q->head + 1) % EVQ_CAP;
        q->n--;
    }
    Ev *ev = &q->buf[(q->head + q->n) % EVQ_CAP];
    ev->type = type;
    snprintf(ev->src, sizeof ev->src, "%s", src);
    q->n++;
    pthread_cond_signal(&q->c);
    pthread_mutex_unlock(&q->m);
    fd_notify(g_sensor_fd);     /* [4] 확인 중(epoll 대기)인 메인 스레드도 깨움 — q/e/t 입력 즉시 반영 */
}

/* 이벤트 하나 꺼내기. timeout 초 동안 없으면 0 (timeout <= 0 이면 기다리지 않음) */
static int evq_pop(EvQueue *q, Ev *out, double timeout)
{
    struct timespec ts = deadline_after(timeout > 0 ? timeout : 0);
    pthread_mutex_lock(&q->m);
    while (q->n == 0) {
        if (timeout <= 0 || pthread_cond_timedwait(&q->c, &q->m, &ts) == ETIMEDOUT) {
            pthread_mutex_unlock(&q->m);
            return 0;
        }
    }
    *out = q->buf[q->head];
    q->head = (q->head + 1) % EVQ_CAP;
    q->n--;
    pthread_mutex_unlock(&q->m);
    return 1;
}

/* ---------------- 외부 프로그램 실행 (subprocess 대신) ---------------- */
/* 성공 시 pid, 실패 시 -1 (errno 설정). out/err 가 -1 이면 /dev/null */
static pid_t spawn(char *const argv[], int out_fd, int err_fd, int new_session)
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
static int run_capture(char *const argv[], char *buf, size_t size, double timeout)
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

/* 백그라운드 재생 프로세스 (Popen 대신) */
typedef struct { pid_t pid; int done; } Proc;

static int proc_running(Proc *p)
{
    if (!p || p->pid <= 0 || p->done) return 0;
    int st;
    pid_t r;
    do { r = waitpid(p->pid, &st, WNOHANG); } while (r < 0 && errno == EINTR);
    if (r == 0) return 1;
    p->done = 1;
    return 0;
}

static void proc_terminate(Proc *p)
{
    if (proc_running(p)) {
        kill(p->pid, SIGTERM);
        waitpid(p->pid, NULL, 0);
        p->done = 1;
    }
}

/* ---------------- GPIO (리눅스 GPIO 문자 장치 v2) ---------------- */
static int g_chip_fd = -2;

static int gpio_chip(void)
{
    if (g_chip_fd != -2) return g_chip_fd;
    int fallback = -1;
    for (int i = 0; i < 16; i++) {
        char path[32];
        snprintf(path, sizeof path, "/dev/gpiochip%d", i);
        int fd = open(path, O_RDWR | O_CLOEXEC);
        if (fd < 0) continue;
        struct gpiochip_info info;
        memset(&info, 0, sizeof info);
        if (ioctl(fd, GPIO_GET_CHIPINFO_IOCTL, &info) == 0 &&
            (strstr(info.label, "pinctrl-bcm") || strstr(info.label, "pinctrl-rp1"))) {
            if (fallback >= 0) close(fallback);
            g_chip_fd = fd;                 /* 라즈베리파이 40핀 헤더 GPIO 칩 */
            return fd;
        }
        if (fallback < 0) fallback = fd; else close(fd);
    }
    g_chip_fd = fallback;
    return fallback;
}

static int gpio_request(int pin, uint64_t flags, char *err, size_t errn)
{
    int chip = gpio_chip();
    if (chip < 0) {
        snprintf(err, errn, "GPIO 칩을 열 수 없음 (/dev/gpiochip* 권한 또는 장치 확인)");
        return -1;
    }
    struct gpio_v2_line_request req;
    memset(&req, 0, sizeof req);
    req.offsets[0] = pin;
    req.num_lines = 1;
    strncpy(req.consumer, "piB", sizeof req.consumer - 1);
    req.config.flags = flags;
    if (ioctl(chip, GPIO_V2_GET_LINE_IOCTL, &req) < 0) {
        int e = errno;
        snprintf(err, errn, "GPIO%d 사용 실패: %s%s", pin, strerror(e),
                 e == EBUSY ? " (다른 프로그램이 사용 중 — Python 버전이 켜져 있는지 확인)" : "");
        return -1;
    }
    return req.fd;
}

static void gpio_set(int fd, int v)
{
    struct gpio_v2_line_values lv = {.bits = v ? 1 : 0, .mask = 1};
    ioctl(fd, GPIO_V2_LINE_SET_VALUES_IOCTL, &lv);
}

static int gpio_get(int fd)
{
    struct gpio_v2_line_values lv = {.bits = 0, .mask = 1};
    if (ioctl(fd, GPIO_V2_LINE_GET_VALUES_IOCTL, &lv) < 0) return -1;
    return (int)(lv.bits & 1);
}

/* ---------------- LCD (HD44780 16x2, 4비트 모드) ----------------
 * 모터/서보 잡음으로 LCD가 4비트 박자를 놓치면 이후 글자가 전부 깨짐.
 * → 글자를 쓸 때마다 초기화 명령(0x03 x3)으로 박자를 다시 맞추고, 화면 전체를 다시 씀.
 * 초기화 실패 시 터미널에 대신 표시 (ConsoleLCD)
 *
 * [개선 2] LCD 비동기 처리
 * 화면 한 번 그리는 데 약 70ms가 걸림 (재동기화 + 32글자 x 4비트 2번).
 * 예전에는 lcd_show()를 부른 스레드가 그동안 멈춰서, 비상 확정 직후나 감지 루프에서 그만큼 늦어졌음.
 * → 전용 LCD 스레드가 그리고, lcd_show()는 "그릴 내용"만 넘기고 바로 돌아옴 (수 µs).
 * 큐 크기는 1 (최신 화면만 보관): 화면은 마지막 내용만 의미 있으므로,
 * 그리는 중에 새 요청이 여러 번 오면 중간 것은 건너뛰고 가장 최신 것만 그림. */
typedef struct {
    int ok;
    int rs, e, d[4];
    pthread_mutex_t m;          /* 아래 '우편함' 보호 */
    pthread_cond_t c;
    char want[2][17];           /* 그려야 할 최신 화면 (크기 1 큐) */
    int dirty, busy;            /* dirty: 새 요청 있음, busy: 지금 그리는 중 */
    long posted, drawn;         /* 요청 수 / 실제로 그린 수 (건너뛴 수 = posted - drawn) */
} Lcd;

static void lcd_write4(Lcd *l, int nibble)
{
    for (int i = 0; i < 4; i++) gpio_set(l->d[i], (nibble >> i) & 1);
    usleep(50);                 /* 데이터 안정 후 */
    gpio_set(l->e, 1);
    usleep(500);                /* E 펄스를 넉넉히 (긴 점퍼선/브레드보드 대비) */
    gpio_set(l->e, 0);
    usleep(200);
}

static void lcd_send(Lcd *l, int value, int is_char)
{
    gpio_set(l->rs, is_char);
    lcd_write4(l, value >> 4);
    lcd_write4(l, value & 0x0F);
}

static void lcd_sync(Lcd *l)    /* 어떤 상태에서든 4비트 모드로 다시 동기화 */
{
    gpio_set(l->rs, 0);
    for (int i = 0; i < 3; i++) { lcd_write4(l, 0x03); usleep(5000); }
    lcd_write4(l, 0x02);
    usleep(1000);
    lcd_send(l, 0x28, 0);       /* 2줄, 5x8 폰트 */
    lcd_send(l, 0x0C, 0);       /* 화면 ON, 커서 OFF */
    lcd_send(l, 0x06, 0);       /* 글자 쓰면 오른쪽으로 이동 */
}

/* 실제로 LCD 핀을 움직여 화면을 그림 — LCD 스레드만 호출 */
static void lcd_draw(Lcd *l, const char *line1, const char *line2)
{
    lcd_sync(l);                /* 매번 박자 재동기화 → 잡음으로 깨져도 다음 표시 때 복구 */
    const char *lines[2] = {line1, line2};
    for (int row = 0; row < 2; row++) {
        lcd_send(l, 0x80 | (0x40 * row), 0);
        size_t n = strlen(lines[row]);
        for (int i = 0; i < 16; i++) {
            unsigned char ch = i < (int)n ? (unsigned char)lines[row][i] : ' ';
            lcd_send(l, ch < 128 ? ch : '?', 1);   /* 영문/숫자만 가능 */
        }
    }
}

/* LCD 전용 스레드: 요청이 오면 가장 최신 화면을 그림 */
static void *lcd_worker(void *arg)
{
    Lcd *l = arg;
    int first = 1;
    for (;;) {
        char w[2][17];
        pthread_mutex_lock(&l->m);
        while (!l->dirty) pthread_cond_wait(&l->c, &l->m);
        memcpy(w, l->want, sizeof w);   /* 최신 내용을 복사해 두고 */
        l->dirty = 0;
        l->busy = 1;
        pthread_mutex_unlock(&l->m);    /* 잠금을 푼 상태에서 그림 → 그리는 동안에도 새 요청을 받을 수 있음 */

        double t0 = mono();
        lcd_draw(l, w[0], w[1]);
        if (first) {
            log_msg("[LCD] 화면 한 번 그리는 시간 %.0fms — 전용 스레드에서 처리 (메인 흐름은 기다리지 않음)",
                    (mono() - t0) * 1000);
            first = 0;
        }

        pthread_mutex_lock(&l->m);
        l->busy = 0;
        l->drawn++;
        pthread_cond_broadcast(&l->c);  /* lcd_flush() 로 기다리는 쪽 깨우기 */
        pthread_mutex_unlock(&l->m);
    }
    return NULL;
}

static int lcd_open(Lcd *l, char *err, size_t errn)
{
    int *fds[6] = {&l->rs, &l->e, &l->d[0], &l->d[1], &l->d[2], &l->d[3]};
    int pins[6] = {PIN_LCD_RS, PIN_LCD_E, PIN_LCD_D[0], PIN_LCD_D[1], PIN_LCD_D[2], PIN_LCD_D[3]};
    pthread_mutex_init(&l->m, NULL);
    cond_init_mono(&l->c);
    l->ok = 0;
    l->dirty = l->busy = 0;
    for (int i = 0; i < 6; i++) *fds[i] = -1;
    for (int i = 0; i < 6; i++) {
        *fds[i] = gpio_request(pins[i], GPIO_V2_LINE_FLAG_OUTPUT, err, errn);
        if (*fds[i] < 0) {
            for (int j = 0; j < i; j++) close(*fds[j]);
            return 0;
        }
    }
    usleep(50000);              /* 전원 켜진 뒤 안정화 */
    lcd_sync(l);
    lcd_send(l, 0x01, 0);       /* 화면 지우기 (처음 한 번만) */
    usleep(3000);
    l->ok = 1;
    start_thread(lcd_worker, l);
    return 1;
}

/* 화면 요청 — 내용만 넘기고 바로 돌아옴 */
static void lcd_show(Lcd *l, const char *line1, const char *line2)
{
    if (!line2) line2 = "";
    if (!l->ok) {
        log_msg("[LCD] %-16s | %-16s", line1, line2);
        return;
    }
    pthread_mutex_lock(&l->m);
    snprintf(l->want[0], sizeof l->want[0], "%s", line1);
    snprintf(l->want[1], sizeof l->want[1], "%s", line2);
    l->dirty = 1;               /* 아직 안 그린 이전 요청이 있으면 덮어씀 (최신 것만 의미 있음) */
    l->posted++;
    pthread_cond_signal(&l->c);
    pthread_mutex_unlock(&l->m);
}

/* 요청한 화면이 실제로 다 그려질 때까지 기다림 (종료 직전 "System Stopped" 표시용) */
static void lcd_flush(Lcd *l, double timeout)
{
    if (!l->ok) return;
    struct timespec ts = deadline_after(timeout);
    pthread_mutex_lock(&l->m);
    while (l->dirty || l->busy)
        if (pthread_cond_timedwait(&l->c, &l->m, &ts) == ETIMEDOUT) break;
    pthread_mutex_unlock(&l->m);
}

/* ---------------- ESP32 (USB 시리얼) ----------------
 * - 시작할 때 ESP32가 없어도 멈추지 않고, 꽂히는 순간 자동 연결
 * - USB가 순간적으로 끊겼다 다시 잡혀도 자동 재연결
 *
 * [개선 3] ESP32 통신 개선
 *  (1) 보내기 큐 + 전용 쓰기 스레드 (스레드 간 통신, IPC)
 *      예전: 메인·키보드·비상표시 스레드가 각자 직접 write() → 한 명이 쓰는 동안(최대 0.5초) 나머지는 대기.
 *      지금: 모두 큐에 넣고 바로 돌아오며, 쓰기는 전용 스레드 하나만 함.
 *      긴급 명령(w/e/s)은 '긴급 큐'로 들어가 일반 명령(f, 층 이동 등)보다 먼저 나감.
 *      층 조회 'f'는 이미 큐에 있으면 또 넣지 않음 (중복 제거).
 *  (2) 뮤텍스 역할 분리
 *      fd_m  : 포트(fd) 열기/닫기 ↔ 쓰기
 *      q_m   : 보내기 큐
 *      ack_m : 응답(ACK) 카운터
 *      하나의 잠금으로 모든 걸 막지 않아서, 포트 재연결 중에도 다른 스레드가 큐에 넣는 건 막히지 않음.
 *  (3) ACK를 '카운터'로 확인
 *      예전: 응답 깃발을 지우고(clear) → w 전송 → 깃발 확인. 이전 w의 응답이 clear 직후 도착하면
 *            이번 w의 응답으로 착각하는 틈이 있었음 (그래서 0ms 응답이 찍히기도 했음).
 *      지금: 응답이 올 때마다 카운터를 1 올림. 보내기 직전 값을 기억해 두고 "그보다 커졌는가"로 판단.
 *            w를 미리 한 번 더 보내던 중복 전송도 없앰 (첫 시도가 곧바로 긴급 큐로 나감).
 *  (4) 연결이 끊겨 있으면 긴급 명령은 최대 3초 동안 재연결을 기다렸다 보내고, 일반 명령은 버림. */
#define TXQ_CAP 16
#define TX_URGENT_WAIT 3.0
typedef struct {
    char cmd[32];
    double t;                   /* 큐에 들어간 시각 */
} TxItem;

typedef struct {
    int no_esp;
    const char *port_arg;
    atomic_int floor;           /* 0 = 모름 */

    pthread_mutex_t fd_m;       /* 포트 */
    int fd;

    pthread_mutex_t q_m;        /* 보내기 큐 */
    pthread_cond_t q_c;
    TxItem urgent[TXQ_CAP], normal[TXQ_CAP];
    int nu, nn, writing;

    pthread_mutex_t ack_m;      /* 비상 응답 카운터 */
    pthread_cond_t ack_c;
    long ack_count;
} Esp;

static int is_urgent(const char *cmd)
{
    return strcmp(cmd, "w") == 0 || strcmp(cmd, "e") == 0 || strcmp(cmd, "s") == 0;
}

static int esp_find_port(Esp *e, char *out, size_t n)
{
    if (e->port_arg) {
        glob_t g;
        int found = glob(e->port_arg, 0, NULL, &g) == 0 && g.gl_pathc > 0;
        globfree(&g);
        if (!found) return 0;
        snprintf(out, n, "%s", e->port_arg);
        return 1;
    }
    glob_t g;
    memset(&g, 0, sizeof g);
    int r1 = glob("/dev/ttyUSB*", 0, NULL, &g);
    glob("/dev/ttyACM*", r1 == 0 ? GLOB_APPEND : 0, NULL, &g);
    if (g.gl_pathc == 0) { globfree(&g); return 0; }
    const char *best = g.gl_pathv[0];
    for (size_t i = 1; i < g.gl_pathc; i++)
        if (strcmp(g.gl_pathv[i], best) < 0) best = g.gl_pathv[i];
    snprintf(out, n, "%s", best);
    globfree(&g);
    return 1;
}

static int esp_open(Esp *e)
{
    char port[PATH_MAX];
    if (!esp_find_port(e, port, sizeof port)) return 0;
    int fd = open(port, O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        log_msg("[ESP] %s 열기 실패: %s", port, strerror(errno));
        return 0;
    }
    struct termios t;
    if (tcgetattr(fd, &t) < 0) {
        log_msg("[ESP] %s 열기 실패: %s", port, strerror(errno));
        close(fd);
        return 0;
    }
    cfmakeraw(&t);
    cfsetispeed(&t, B115200);
    cfsetospeed(&t, B115200);
    t.c_cflag |= CLOCAL | CREAD;
    t.c_cflag &= ~(CRTSCTS | HUPCL);
    t.c_cc[VMIN] = 0;
    t.c_cc[VTIME] = 0;
    if (tcsetattr(fd, TCSANOW, &t) < 0) {
        log_msg("[ESP] %s 설정 실패: %s", port, strerror(errno));
        close(fd);
        return 0;
    }
    int bits = TIOCM_DTR | TIOCM_RTS;
    ioctl(fd, TIOCMBIC, &bits);     /* DTR/RTS 끄기 — ESP32 리셋을 줄이기 위한 설정 (보드에 따라 효과 다름) */
    log_msg("ESP32 연결: %s — 부팅 대기 2초", port);
    sleep_s(2);
    tcflush(fd, TCIFLUSH);
    pthread_mutex_lock(&e->fd_m);
    e->fd = fd;
    pthread_mutex_unlock(&e->fd_m);
    return 1;
}

static void esp_reconnect(Esp *e)
{
    pthread_mutex_lock(&e->fd_m);
    int old_fd = e->fd;
    e->fd = -1;
    pthread_mutex_unlock(&e->fd_m);
    if (old_fd >= 0) close(old_fd);    /* [6] close는 연결 Lock 밖 */
    log_msg("[ESP] 연결 대기 중... (USB 케이블 확인)");
    while (!stopping()) {
        if (esp_open(e)) {
            log_msg("[ESP] 연결 완료");
            return;
        }
        sleep_s(1);
    }
}

/* ESP32 출력에서 층 번호 찾기: 정규식 floor\D{0,10}([1-5]) 와 같음 (대소문자 무시) */
static int parse_floor(const char *s)
{
    for (const char *p = strcasestr(s, "floor"); p; p = strcasestr(p + 1, "floor")) {
        const char *q = p + 5;
        int k = 0;
        while (*q && !isdigit((unsigned char)*q) && k < 10) { q++; k++; }
        if (*q >= '1' && *q <= '5') return *q - '0';
    }
    return 0;
}

static void esp_handle_line(Esp *e, char *raw)
{
    char *line = strip(raw);
    if (!*line) return;
    /* [4,6] 로그 출력 대기보다 상태/ACK 알림을 먼저 처리한다. */
    int fl = parse_floor(line);
    if (fl) atomic_store(&e->floor, fl);
    if (strcasestr(line, "emergency triggered") || strcasestr(line, "already emergency")) {
        pthread_mutex_lock(&e->ack_m);
        e->ack_count++;                 /* 응답이 올 때마다 1씩 증가 */
        pthread_cond_broadcast(&e->ack_c);
        pthread_mutex_unlock(&e->ack_m);
    }
    pthread_mutex_lock(&g_out);
    printf("    [ESP] %s\n", line);
    fflush(stdout);
    pthread_mutex_unlock(&g_out);
}

/* 읽기 스레드: ESP32 출력을 줄 단위로 읽음, 끊기면 재연결 */
static void *esp_reader(void *arg)
{
    Esp *e = arg;
    char line[512];
    size_t len = 0;
    double last_rx = 0;
    while (!stopping()) {
        pthread_mutex_lock(&e->fd_m);
        int fd = e->fd;
        pthread_mutex_unlock(&e->fd_m);
        if (fd < 0) {
            esp_reconnect(e);
            len = 0;
            continue;
        }
        struct pollfd pf = {fd, POLLIN, 0};
        int r = poll(&pf, 1, 100);
        const char *why = NULL;
        char whybuf[128];
        if (r < 0) {
            if (errno == EINTR) continue;
            snprintf(whybuf, sizeof whybuf, "%s", strerror(errno));
            why = whybuf;
        } else if (r == 0) {
            if (len && mono() - last_rx > 0.2) {   /* 줄바꿈 없이 끝난 출력도 표시 */
                line[len] = '\0';
                esp_handle_line(e, line);
                len = 0;
            }
            continue;
        } else if (!(pf.revents & POLLIN)) {
            why = "장치 오류 (USB 분리?)";
        } else {
            char buf[256];
            ssize_t n = read(fd, buf, sizeof buf);
            if (n < 0) {
                if (errno == EAGAIN || errno == EINTR) continue;
                snprintf(whybuf, sizeof whybuf, "%s", strerror(errno));
                why = whybuf;
            } else if (n == 0) {
                why = "장치가 데이터를 주지 않음 (USB 분리?)";
            } else {
                last_rx = mono();
                for (ssize_t i = 0; i < n; i++) {
                    if (buf[i] == '\n') {
                        line[len] = '\0';
                        esp_handle_line(e, line);
                        len = 0;
                    } else if (len < sizeof line - 1) {
                        line[len++] = buf[i];
                    }
                }
                continue;
            }
        }
        if (stopping()) return NULL;
        log_msg("[ESP] 연결 끊김: %s", why);
        esp_reconnect(e);
        len = 0;
    }
    return NULL;
}

/* 실제 쓰기 (쓰기 스레드만 호출). 성공 1, 실패 0 */
static int esp_write_now(Esp *e, const TxItem *it, int urgent)
{
    char buf[40];
    int n = snprintf(buf, sizeof buf, "%s\n", it->cmd);
    int fd = -1, error = 0;
    for (;;) {                                       /* 끊겨 있으면 긴급 명령만 재연결을 잠깐 기다림 */
        /* [6] fd_m 은 FD 복제하는 짧은 구간만 잡음 → 쓰는 동안(최대 0.5초) 읽기/재연결 스레드가 막히지 않음.
           복제본을 쓰므로 그 사이 재연결이 원본을 닫아도 엉뚱한 FD에 쓰는 일이 없음 */
        pthread_mutex_lock(&e->fd_m);
        int connected = e->fd >= 0;
        if (connected) {
            fd = fcntl(e->fd, F_DUPFD_CLOEXEC, 0);
            if (fd < 0) error = errno;
        }
        pthread_mutex_unlock(&e->fd_m);
        if (fd >= 0 || error) break;
        if (!urgent || mono() - it->t > TX_URGENT_WAIT) {
            log_msg("[ESP] 연결 끊김 상태 — '%s' 전송 실패%s", it->cmd, urgent ? " (3초 기다려도 연결 안 됨)" : "");
            return 0;
        }
        sleep_s(0.1);
    }
    int off = 0;
    double deadline = mono() + 0.5;                  /* 쓰기 제한시간 0.5초 */
    while (!error && off < n) {
        double left = deadline - mono();
        if (left <= 0) { error = ETIMEDOUT; break; }
        ssize_t w = write(fd, buf + off, (size_t)(n - off));
        if (w > 0) { off += (int)w; continue; }
        if (w < 0 && errno == EINTR) continue;
        if (w < 0 && errno != EAGAIN && errno != EWOULDBLOCK) { error = errno; break; }
        struct pollfd pf = {fd, POLLOUT, 0};
        int r = poll(&pf, 1, (int)ceil(left * 1000));
        if (r < 0 && errno != EINTR) error = errno;
        else if (r > 0 && (pf.revents & (POLLERR | POLLHUP | POLLNVAL))) error = EIO;
    }
    if (fd >= 0) close(fd);
    if (error) {                                     /* 로그는 Lock 밖에서 */
        log_msg("[ESP] '%s' 전송 실패: %s", it->cmd, strerror(error));
        return 0;
    }
    return 1;
}

/* 쓰기 스레드: 긴급 큐 → 일반 큐 순서로 하나씩 꺼내 보냄 */
static void *esp_writer(void *arg)
{
    Esp *e = arg;
    for (;;) {
        TxItem it;
        int urgent;
        pthread_mutex_lock(&e->q_m);
        while (e->nu == 0 && e->nn == 0) pthread_cond_wait(&e->q_c, &e->q_m);
        if (e->nu) {                                 /* 긴급 먼저 */
            it = e->urgent[0];
            memmove(e->urgent, e->urgent + 1, --e->nu * sizeof(TxItem));
            urgent = 1;
        } else {
            it = e->normal[0];
            memmove(e->normal, e->normal + 1, --e->nn * sizeof(TxItem));
            urgent = 0;
        }
        e->writing = 1;
        pthread_mutex_unlock(&e->q_m);

        esp_write_now(e, &it, urgent);

        pthread_mutex_lock(&e->q_m);
        e->writing = 0;
        pthread_cond_broadcast(&e->q_c);             /* esp_flush() 로 기다리는 쪽 깨우기 */
        pthread_mutex_unlock(&e->q_m);
    }
    return NULL;
}

static void esp_init(Esp *e, int no_esp, const char *port)
{
    e->no_esp = no_esp;
    e->port_arg = port;
    e->fd = -1;
    atomic_store(&e->floor, 0);
    pthread_mutex_init(&e->fd_m, NULL);
    pthread_mutex_init(&e->q_m, NULL);
    cond_init_mono(&e->q_c);
    pthread_mutex_init(&e->ack_m, NULL);
    cond_init_mono(&e->ack_c);
    e->nu = e->nn = e->writing = 0;
    e->ack_count = 0;
    if (no_esp) return;
    if (!esp_open(e))
        log_msg("[ESP] ESP32를 찾을 수 없음 (/dev/ttyUSB*, /dev/ttyACM*) — 연결될 때까지 계속 찾음");
    start_thread(esp_reader, e);
    start_thread(esp_writer, e);
}

/* 명령을 큐에 넣고 바로 돌아옴. w/e/s 는 자동으로 긴급 큐 */
static int esp_send(Esp *e, const char *cmd)
{
    if (e->no_esp) {
        log_msg("[ESP 없음] '%s' 전송 생략", cmd);
        return 0;
    }
    if (strlen(cmd) >= sizeof ((TxItem *)0)->cmd) {
        log_msg("[ESP] 명령이 너무 김 — 전송 생략");
        return 0;
    }
    int urgent = is_urgent(cmd);
    pthread_mutex_lock(&e->q_m);
    TxItem *q = urgent ? e->urgent : e->normal;
    int *n = urgent ? &e->nu : &e->nn;
    if (!urgent && strcmp(cmd, "f") == 0) {          /* 층 조회는 이미 대기 중이면 또 넣지 않음 */
        for (int i = 0; i < *n; i++)
            if (strcmp(q[i].cmd, "f") == 0) { pthread_mutex_unlock(&e->q_m); return 1; }
    }
    if (*n == TXQ_CAP) {                             /* 가득 차면 가장 오래된 것 버림 */
        log_msg("[ESP] 보내기 큐가 가득 참 — '%s' 버림", q[0].cmd);
        memmove(q, q + 1, (TXQ_CAP - 1) * sizeof(TxItem));
        (*n)--;
    }
    snprintf(q[*n].cmd, sizeof q[*n].cmd, "%s", cmd);
    q[*n].t = mono();
    (*n)++;
    pthread_cond_signal(&e->q_c);
    pthread_mutex_unlock(&e->q_m);
    return 1;
}

/* 큐에 쌓인 명령이 다 나갈 때까지 기다림 (종료 직전 's' 전송 확인용) */
static void esp_flush(Esp *e, double timeout)
{
    if (e->no_esp) return;
    struct timespec ts = deadline_after(timeout);
    pthread_mutex_lock(&e->q_m);
    while (e->nu || e->nn || e->writing)
        if (pthread_cond_timedwait(&e->q_c, &e->q_m, &ts) == ETIMEDOUT) break;
    pthread_mutex_unlock(&e->q_m);
}

/* 'w' 전송 후 ESP32 응답(ACK) 확인, 없으면 재전송 (중복 비상은 ESP32가 무시하므로 안전) */
static int esp_send_emergency(Esp *e, int retries, double wait)
{
    if (e->no_esp) {
        esp_send(e, "w");
        return 0;
    }
    pthread_mutex_lock(&e->ack_m);
    long base = e->ack_count;                        /* 보내기 전 카운터 값 기억 */
    pthread_mutex_unlock(&e->ack_m);
    double t0 = mono();
    for (int i = 0; i < retries; i++) {
        esp_send(e, "w");
        log_msg("ESP32에 'w' 전송 (%d회)", i + 1);
        struct timespec ts = deadline_after(wait);
        pthread_mutex_lock(&e->ack_m);
        while (e->ack_count == base)
            if (pthread_cond_timedwait(&e->ack_c, &e->ack_m, &ts) == ETIMEDOUT) break;
        int ok = e->ack_count != base;               /* 보낸 뒤에 응답이 하나라도 왔는가 */
        pthread_mutex_unlock(&e->ack_m);
        if (ok) {
            log_msg("[타이밍] w 전송 → ESP32 응답까지 %.0fms", (mono() - t0) * 1000);
            return 1;
        }
    }
    return 0;
}

static void esp_close(Esp *e)
{
    if (e->no_esp) return;
    esp_send(e, "s");
    esp_flush(e, 1.0);                               /* 's' 가 실제로 나갈 때까지 */
    pthread_mutex_lock(&e->fd_m);
    int old_fd = e->fd;
    e->fd = -1;
    pthread_mutex_unlock(&e->fd_m);
    if (old_fd >= 0) close(old_fd);                  /* [6] close는 Lock 밖 */
}

/* ---------------- 스피커 ---------------- */
static void put_le(FILE *f, uint32_t v, int bytes)
{
    for (int i = 0; i < bytes; i++) fputc((v >> (8 * i)) & 0xFF, f);
}

static void make_beep(const char *path)
{
    const int rate = 44100, n = 3;
    const double freq = 1500, amp = 0.95;
    int non = (int)(rate * 0.2), noff = (int)(rate * 0.1), fade = (int)(rate * 0.01);
    int total = n * (non + noff);
    int16_t *pcm = calloc(total, sizeof *pcm);
    if (!pcm) return;
    int k = 0;
    for (int r = 0; r < n; r++) {
        for (int i = 0; i < non; i++) {
            double v = sin(2 * M_PI * freq * i / rate);
            if (i < fade) v *= (double)i / (fade - 1);                     /* 앞뒤 10ms 페이드 */
            if (i >= non - fade) v *= (double)(non - 1 - i) / (fade - 1);
            pcm[k++] = (int16_t)(v * amp * 32767);
        }
        k += noff;
    }
    FILE *f = fopen(path, "wb");
    if (!f) { free(pcm); log_msg("[스피커] 경고음 파일 생성 실패: %s", path); return; }
    uint32_t data = total * 2;
    fwrite("RIFF", 1, 4, f); put_le(f, 36 + data, 4); fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f); put_le(f, 16, 4); put_le(f, 1, 2); put_le(f, 1, 2);
    put_le(f, rate, 4); put_le(f, rate * 2, 4); put_le(f, 2, 2); put_le(f, 16, 2);
    fwrite("data", 1, 4, f); put_le(f, data, 4);
    for (int i = 0; i < total; i++) put_le(f, (uint16_t)pcm[i], 2);
    fclose(f);
    free(pcm);
}

/* USB 스피커가 꽂혀 있으면 이름으로 지정한 장치 문자열 반환 (card 번호가 바뀌어도 동작) */
static char *speaker_device_default(void)
{
    static char dev[64];
    FILE *f = fopen("/proc/asound/cards", "r");
    if (!f) return NULL;
    char all[8192];
    size_t n = fread(all, 1, sizeof all - 1, f);
    fclose(f);
    all[n] = '\0';
    char *w = all;
    for (char *r = all; *r; r++) if (*r != ' ') *w++ = *r;
    *w = '\0';
    if (!strstr(all, "[" SPEAKER_CARD)) return NULL;
    snprintf(dev, sizeof dev, "plughw:CARD=%s,DEV=0", SPEAKER_CARD);
    return dev;
}

/* amixer로 USB 스피커 하드웨어 볼륨 설정 (조절 항목 이름이 PCM/Speaker 등 달라도 자동으로 찾음) */
static void set_speaker_volume(int percent)
{
    char out[4096];
    char *argv1[] = {"amixer", "-c", SPEAKER_CARD, "scontrols", NULL};
    if (run_capture(argv1, out, sizeof out, 3) < 0) {
        log_msg("[스피커] 볼륨 설정 실패: amixer 실행 불가 (%s)", strerror(errno));
        return;
    }
    char names[16][64], joined[1100] = "";
    int cnt = 0;
    for (char *p = out; (p = strchr(p, '\'')) && cnt < 16;) {
        char *q = strchr(p + 1, '\'');
        if (!q) break;
        snprintf(names[cnt], sizeof names[cnt], "%.*s", (int)(q - p - 1), p + 1);
        cnt++;
        p = q + 1;
    }
    if (!cnt) {
        log_msg("[스피커] 볼륨 조절 항목을 찾지 못함 (card %s)", SPEAKER_CARD);
        return;
    }
    char pct[16];
    snprintf(pct, sizeof pct, "%d%%", percent);
    for (int i = 0; i < cnt; i++) {
        char *argv2[] = {"amixer", "-q", "-c", SPEAKER_CARD, "sset", names[i], pct, NULL};
        run_capture(argv2, NULL, 0, 3);
        if (i) strcat(joined, ", ");
        strcat(joined, names[i]);
    }
    log_msg("[스피커] 볼륨 %d%% 설정 (%s)", percent, joined);
}

/* arecord -l 에서 녹음 장치를 찾아 plughw:N,M 반환. USB 스피커에 달린 마이크는 건너뜀 */
static char *mic_device_default(void)
{
    static char dev[32];
    char out[8192];
    char *argv[] = {"arecord", "-l", NULL};
    if (run_capture(argv, out, sizeof out, 3) < 0) return NULL;
    for (char *line = strtok(out, "\n"); line; line = strtok(NULL, "\n")) {
        int card;
        if (strncmp(line, "card ", 5) != 0 || sscanf(line + 5, "%d:", &card) != 1) continue;
        if (strstr(line, SPEAKER_CARD)) continue;
        for (char *p = strstr(line, "device "); p; p = strstr(p + 1, "device ")) {
            int devn;
            if (isdigit((unsigned char)p[7]) && sscanf(p + 7, "%d", &devn) == 1) {
                snprintf(dev, sizeof dev, "plughw:%d,%d", card, devn);
                return dev;
            }
        }
    }
    return NULL;
}

/* 재생을 시작만 하고 바로 돌아옴 (재생 중에도 센서 감지 가능). 끊을 땐 proc_terminate() */
static Proc play_async(const char *path, const char *device)
{
    Proc p = {-1, 1};
    char *argv[6];
    int i = 0;
    argv[i++] = "aplay";
    argv[i++] = "-q";
    if (device) { argv[i++] = "-D"; argv[i++] = (char *)device; }
    argv[i++] = (char *)path;
    argv[i] = NULL;
    pid_t pid = spawn(argv, -1, -1, 0);
    if (pid < 0) {
        log_msg("[스피커] 재생 실패: aplay 실행 불가 (%s)", strerror(errno));
        return p;
    }
    p.pid = pid;
    p.done = 0;
    return p;
}

static void play(const char *path, const char *device)
{
    Proc p = play_async(path, device);
    double t0 = mono();
    while (proc_running(&p)) {
        if (mono() - t0 > 10) { proc_terminate(&p); log_msg("[스피커] 재생 실패: 시간 초과"); break; }
        sleep_s(0.05);
    }
}

static double load_mic_db_voice(void)
{
    FILE *f = fopen(g_calib_file, "r");
    if (f) {
        char buf[4096];
        size_t n = fread(buf, 1, sizeof buf - 1, f);
        fclose(f);
        buf[n] = '\0';
        char *p = strstr(buf, "\"mic_db_voice\"");
        if (p && (p = strchr(p, ':'))) {
            char *end;
            double v = strtod(p + 1, &end);
            if (end != p + 1) {
                char *base = strrchr(g_calib_file, '/');
                log_msg("[마이크] 음성 재생 중 기준 %.1f dBFS (보정값 %s)", v, base ? base + 1 : g_calib_file);
                return v;
            }
        }
    }
    log_msg("[마이크] 음성 재생 중 기준 %.1f dBFS (기본값 — './piB_main --calibrate' 로 한 번 보정 권장)",
            MIC_DB_VOICE_DEFAULT);
    return MIC_DB_VOICE_DEFAULT;
}

/* ---------------- 마이크 ----------------
 * arecord로 계속 녹음하며 50ms마다 음량(dBFS) 계산. 0 dBFS가 최대, 조용하면 -60 근처 */
#define MIC_RATE 16000
#define MIC_BLOCK 800
#define MIC_HISTORY 128
typedef struct { uint64_t seq; double t, db; } MicSample;
typedef struct {
    pid_t pid;
    int out_fd, err_fd;
    pthread_mutex_t m;
    double db, baseline;
    int has_baseline;
    uint64_t seq;               /* [4,5] 실제 PCM 블록 번호 */
    MicSample history[MIC_HISTORY];
    atomic_int ok, track_baseline;
} Mic;

static double mic_db(Mic *mc)
{
    pthread_mutex_lock(&mc->m);
    double v = mc->db;
    pthread_mutex_unlock(&mc->m);
    return v;
}

static int mic_baseline(Mic *mc, double *out)
{
    pthread_mutex_lock(&mc->m);
    int has = mc->has_baseline;
    if (has) *out = mc->baseline;
    pthread_mutex_unlock(&mc->m);
    return has;
}

/* [4,5,6] 최신값 대신 아직 읽지 않은 PCM 블록들을 복사한다.
   Lock 안에서는 작은 메모리 복사만, 판정/로그는 호출자가 Lock 밖에서. */
static uint64_t mic_cursor(Mic *mc)
{
    pthread_mutex_lock(&mc->m);
    uint64_t seq = mc->seq;
    pthread_mutex_unlock(&mc->m);
    return seq;
}

static size_t mic_samples(Mic *mc, uint64_t *cursor, MicSample out[MIC_HISTORY], int *lost)
{
    pthread_mutex_lock(&mc->m);
    uint64_t end = mc->seq;
    *lost = end - *cursor > MIC_HISTORY;
    if (*lost) *cursor = end - MIC_HISTORY;
    size_t n = 0;
    while (*cursor < end) {
        ++*cursor;
        out[n++] = mc->history[*cursor % MIC_HISTORY];
    }
    pthread_mutex_unlock(&mc->m);
    return n;
}

static void *mic_loop(void *arg)
{
    Mic *mc = arg;
    unsigned char buf[MIC_BLOCK * 2];
    while (!stopping()) {
        size_t got = 0;
        while (got < sizeof buf) {
            ssize_t n = read(mc->out_fd, buf + got, sizeof buf - got);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            got += n;
        }
        if (got < sizeof buf) {
            if (stopping()) return NULL;
            char err[1024];
            ssize_t n = read(mc->err_fd, err, sizeof err - 1);
            err[n > 0 ? n : 0] = '\0';
            char *e = strip(err);
            atomic_store(&mc->ok, 0);
            fd_notify(g_sensor_fd);
            log_msg("[마이크] 녹음 중단 — %s", *e ? e : "장치 확인 필요 (arecord -l)");
            return NULL;
        }
        atomic_store(&mc->ok, 1);
        double sum = 0;
        for (int i = 0; i < MIC_BLOCK; i++) {
            int16_t s = (int16_t)(buf[2 * i] | (buf[2 * i + 1] << 8));
            sum += (double)s * s;
        }
        double rms = sqrt(sum / MIC_BLOCK) + 1e-9;
        double db = 20 * log10(rms / 32768);
        double captured = mono();    /* 블록 수신 완료 시각 (ADC 하드웨어 시각 아님) */
        pthread_mutex_lock(&mc->m);
        mc->db = db;
        ++mc->seq;
        mc->history[mc->seq % MIC_HISTORY] = (MicSample){mc->seq, captured, db};
        if (atomic_load(&mc->track_baseline)) {     /* 평상시 주변 소음 수준 기억 */
            mc->baseline = mc->has_baseline ? 0.98 * mc->baseline + 0.02 * db : db;
            mc->has_baseline = 1;
        }
        pthread_mutex_unlock(&mc->m);
        fd_notify(g_sensor_fd);       /* [4] 새 블록이 있을 때만 확인 스레드를 깨움 */
    }
    return NULL;
}

static void mic_start(Mic *mc, const char *device)
{
    pthread_mutex_init(&mc->m, NULL);
    mc->db = -100.0;
    mc->has_baseline = 0;
    mc->seq = 0;
    mc->pid = -1;
    atomic_store(&mc->ok, 0);
    atomic_store(&mc->track_baseline, 1);
    int po[2], pe[2];
    if (pipe2(po, O_CLOEXEC) < 0 || pipe2(pe, O_CLOEXEC) < 0) {
        log_msg("[마이크] 파이프 생성 실패");
        return;
    }
    char rate[16];
    snprintf(rate, sizeof rate, "%d", MIC_RATE);
    char *argv[13];              /* -D 장치 + NULL까지 수용 */
    int i = 0;
    argv[i++] = "arecord"; argv[i++] = "-q"; argv[i++] = "-f"; argv[i++] = "S16_LE";
    argv[i++] = "-c"; argv[i++] = "1"; argv[i++] = "-r"; argv[i++] = rate;
    argv[i++] = "-t"; argv[i++] = "raw";
    if (device) { argv[i++] = "-D"; argv[i++] = (char *)device; }
    argv[i] = NULL;
    pid_t pid = spawn(argv, po[1], pe[1], 1);
    close(po[1]);
    close(pe[1]);
    if (pid < 0) {
        close(po[0]);
        close(pe[0]);
        log_msg("[마이크] arecord 없음 — sudo apt install alsa-utils");
        return;
    }
    mc->pid = pid;
    mc->out_fd = po[0];
    mc->err_fd = pe[0];
    log_msg("[마이크] 장치: %s", device ? device : "기본 장치");
    start_thread(mic_loop, mc);
}

static void mic_stop(Mic *mc)
{
    if (mc->pid > 0) kill(mc->pid, SIGTERM);
}

/* ---------------- 진동 센서 (SW-420) ----------------
 * [4,5] GPIO edge + timerfd + reset eventfd를 epoll로 대기한다.
 * 양쪽 edge를 세고, 논리 HIGH(진동 활성) 유지 중에는 노크를 종료하지 않는다.
 * 마지막 비활성 edge 이후 120ms 동안 조용하면 노크 하나를 확정한다. */
#define MAX_KNOCKS 64
#define KNOCK_EP_GPIO  1
#define KNOCK_EP_TIMER 2
#define KNOCK_EP_RESET 3
typedef struct {
    int fd, ep, timer, reset_fd;
    pthread_mutex_t m;
    atomic_int verbose, count;
    atomic_long total_pulses;
    double knocks[MAX_KNOCKS];
    int nknocks;
    int in_burst, burst_pulses, active;
    double burst_start, last_active, reset_at, confirmed_at;
} Knock;

typedef struct {
    int valid, pulses, count, confirmed;
    double length;
    const char *reason;
} KnockReport;

/* 호출자는 k->m 보유. 상태 변경만 수행하고 로그/알림/시스템콜은 밖에서. */
static void knock_finish_locked(Knock *k, KnockReport *r)
{
    double start = k->burst_start;
    double length = k->last_active - start;
    int pulses = k->burst_pulses;
    *r = (KnockReport){.valid=1, .pulses=pulses, .length=length};
    k->in_burst = 0;
    if (pulses < KNOCK_MIN_PULSES) r->reason = "잡음";
    else if (length > KNOCK_MAX_LEN) r->reason = "지속 진동";
    else if (k->nknocks && start - k->knocks[k->nknocks - 1] < KNOCK_MIN_INTERVAL)
        r->reason = "너무 붙음";
    if (!r->reason) {
        int j = 0;
        for (int i = 0; i < k->nknocks; i++)
            if (start - k->knocks[i] <= KNOCK_PAIR_WINDOW) k->knocks[j++] = k->knocks[i];
        if (j == MAX_KNOCKS) { memmove(k->knocks, k->knocks + 1, (j - 1) * sizeof(double)); j--; }
        k->knocks[j++] = start;
        k->nknocks = j;
        atomic_store(&k->count, j);
        if (j >= KNOCKS_NEEDED && k->confirmed_at == 0) {
            k->confirmed_at = k->last_active + KNOCK_GAP;
            r->confirmed = 1;
        }
    }
    r->count = k->nknocks;
}

static void knock_report(Knock *k, const KnockReport *r)
{
    if (!r->valid) return;
    if (r->confirmed) fd_notify(g_sensor_fd);
    if (!atomic_load(&k->verbose)) return;
    if (r->reason) log_msg("[진동] 무시 (%s: 펄스 %d개, 길이 %.0fms)", r->reason, r->pulses, r->length * 1000);
    else log_msg("[진동] 노크 인정 (펄스 %d개, 길이 %.0fms) → %.0f초 안에 %d번",
                 r->pulses, r->length * 1000, KNOCK_PAIR_WINDOW, r->count);
}

/* reset 시 HIGH 상태였다면 기존 동작처럼 새 관측 구간부터 활성으로 취급. */
static void knock_seed_locked(Knock *k)
{
    if (k->active && !k->in_burst) {
        k->in_burst = 1;
        k->burst_start = k->last_active = k->reset_at;
        k->burst_pulses = 1;
    }
}

static void knock_on_edge(Knock *k, double t, int active)
{
    KnockReport r = {0};
    pthread_mutex_lock(&k->m);
    atomic_fetch_add(&k->total_pulses, 1);
    if (t < k->reset_at) {
        /* reset 이전에 커널 큐에 쌓인 edge는 새 노크로 세지 않는다. */
        k->active = active;
        pthread_mutex_unlock(&k->m);
        return;
    }
    knock_seed_locked(k);
    /* 스케줄링이 늦어 timer와 새 edge가 함께 도착해도 실제 edge 시각으로 분리. */
    if (k->in_burst && !k->active && t - k->last_active >= KNOCK_GAP)
        knock_finish_locked(k, &r);
    if (!k->in_burst) { k->in_burst = 1; k->burst_start = t; k->burst_pulses = 0; }
    k->active = active;
    k->burst_pulses++;
    k->last_active = t;
    pthread_mutex_unlock(&k->m);
    knock_report(k, &r);
}

static double knock_update(Knock *k, double now)
{
    KnockReport r = {0};
    double deadline = 0;
    pthread_mutex_lock(&k->m);
    knock_seed_locked(k);
    if (k->in_burst && !k->active) {
        deadline = k->last_active + KNOCK_GAP;
        if (now >= deadline) { knock_finish_locked(k, &r); deadline = 0; }
    }
    pthread_mutex_unlock(&k->m);
    knock_report(k, &r);
    return deadline;
}

static double knock_confirmed(Knock *k)
{
    if (!k) return 0;
    pthread_mutex_lock(&k->m);
    double t = k->confirmed_at;
    pthread_mutex_unlock(&k->m);
    return t;
}

static void *knock_loop(void *arg)
{
    Knock *k = arg;
    struct epoll_event events[3];
    while (!stopping()) {
        int n = epoll_wait(k->ep, events, 3, -1);
        if (n < 0) { if (errno == EINTR) continue; break; }
        int gpio_ready = 0, error = 0;
        for (int i = 0; i < n; i++) {
            if (events[i].data.u32 == KNOCK_EP_GPIO) {
                if (events[i].events & (EPOLLERR | EPOLLHUP)) error = 1;
                gpio_ready = 1;
            } else if (events[i].data.u32 == KNOCK_EP_TIMER) {
                fd_drain(k->timer);
                gpio_ready = 1;    /* timer와 동시에 도착한 edge를 먼저 처리 */
            } else if (events[i].data.u32 == KNOCK_EP_RESET) {
                fd_drain(k->reset_fd);
                gpio_ready = 1;
            }
        }
        if (error) break;
        if (gpio_ready) {
            struct gpio_v2_line_event ev[32];
            for (;;) {
                ssize_t bytes = read(k->fd, ev, sizeof ev);
                if (bytes < 0 && errno == EINTR) continue;
                if (bytes < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
                if (bytes <= 0 || bytes % (ssize_t)sizeof ev[0]) { error = 1; break; }
                for (ssize_t i = 0; i < bytes / (ssize_t)sizeof ev[0]; i++)
                    knock_on_edge(k, ev[i].timestamp_ns / 1e9,
                                  ev[i].id == GPIO_V2_LINE_EVENT_RISING_EDGE);
            }
        }
        if (error || timer_at(k->timer, knock_update(k, mono())) < 0) break;
    }
    if (!stopping()) log_msg("[진동] GPIO/epoll/timerfd 오류 — 센서 감지 중단");
    return NULL;
}

/* 실패하면 NULL (그 경우 마이크로만 확인) */
static Knock *knock_open(int pin, int active_low)
{
    char err[256];
    uint64_t flags = GPIO_V2_LINE_FLAG_INPUT | GPIO_V2_LINE_FLAG_EDGE_RISING | GPIO_V2_LINE_FLAG_EDGE_FALLING;
    if (active_low) flags |= GPIO_V2_LINE_FLAG_ACTIVE_LOW;
    int fd = gpio_request(pin, flags, err, sizeof err);
    if (fd < 0) {
        log_msg("[진동] 센서 초기화 실패 (%s) — 마이크로만 확인", err);
        return NULL;
    }
    Knock *k = calloc(1, sizeof *k);
    if (!k) { close(fd); return NULL; }
    k->fd = fd;
    k->ep = k->timer = k->reset_fd = -1;
    pthread_mutex_init(&k->m, NULL);
    atomic_init(&k->count, 0);
    atomic_init(&k->verbose, 0);
    atomic_init(&k->total_pulses, 0);
    int fl = fcntl(fd, F_GETFL);
    int initial = gpio_get(fd);
    k->reset_at = mono();
    k->active = initial > 0;
    if (initial < 0 || fl < 0 || fcntl(fd, F_SETFL, fl | O_NONBLOCK) < 0) goto fail;
    k->ep = epoll_create1(EPOLL_CLOEXEC);
    k->timer = timerfd_create(CLOCK_MONOTONIC, TFD_NONBLOCK | TFD_CLOEXEC);
    k->reset_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (k->ep < 0 || k->timer < 0 || k->reset_fd < 0 ||
        ep_add(k->ep, fd, KNOCK_EP_GPIO) < 0 || ep_add(k->ep, k->timer, KNOCK_EP_TIMER) < 0 ||
        ep_add(k->ep, k->reset_fd, KNOCK_EP_RESET) < 0) goto fail;
    fd_notify(k->reset_fd);         /* 초기 논리 레벨부터 반영 */
    if (start_thread(knock_loop, k)) return k;
fail:
    log_msg("[진동] 이벤트 초기화 실패 — 마이크로만 확인");
    if (k->ep >= 0) close(k->ep);
    if (k->timer >= 0) close(k->timer);
    if (k->reset_fd >= 0) close(k->reset_fd);
    close(fd);
    pthread_mutex_destroy(&k->m);
    free(k);
    return NULL;
}

static void knock_reset(Knock *k)
{
    if (!k) return;
    pthread_mutex_lock(&k->m);
    k->reset_at = mono();
    k->nknocks = 0;
    atomic_store(&k->count, 0);
    k->in_burst = 0;
    k->confirmed_at = 0;
    pthread_mutex_unlock(&k->m);
    fd_notify(k->reset_fd);         /* worker가 이전 타이머를 재설정 */
}

/* ---------------- 설정값 (명령행 인자) ---------------- */
typedef struct {
    int port;
    const char *esp_port;
    int no_esp;
    const char *mic_device;
    const char *speaker_device;
    int volume;
    const char *voice;
    int has_mic_db;
    double mic_db;
    int has_mic_db_voice;
    double mic_db_voice;
    int calibrate, mic_auto, vib_active_low, test;
} Args;

/* ---------------- 메인 ---------------- */
enum { IDLE, ALERT, EMERGENCY };
static const char *STATE_NAME[] = {"IDLE", "ALERT", "EMERGENCY"};
enum { CONF_NONE, CONF_VOICE, CONF_KNOCK };

static struct {
    Args a;
    Lcd lcd;
    Esp esp;
    Mic mic;
    Knock *knock;
    double mic_db_voice;
    atomic_int state;           /* 쓰기는 fsm_set() (메인 스레드)만, 다른 스레드는 읽기만 */
    atomic_int running, emerg_gen;
    EvQueue events;             /* UDP/키보드 → 메인 */
    pthread_t main_tid;
} A;

/* ---------------- 상태 머신 (FSM) ----------------
 * [개선 1] 상태 변경 단일화
 * 상태를 바꾸는 곳은 이 함수 하나뿐이고, 메인 스레드에서만 부를 수 있다.
 * 허용된 전이만 통과시킨다:
 *
 *        위험 신호            소리/노크 확인
 *   IDLE ─────────▶ ALERT ─────────────▶ EMERGENCY
 *     ▲               │ 시간 초과(확인 없음)    │ e 입력
 *     └───────────────┴──────────────────────┘
 */
static const int FSM_ALLOWED[3][3] = {
    /* 다음:   IDLE  ALERT  EMERGENCY */
    /* IDLE */ {0,    1,     0},
    /* ALERT */{1,    0,     1},
    /* EMERG */{1,    0,     0},
};

static int fsm_set(int to, const char *why)
{
    if (!pthread_equal(pthread_self(), A.main_tid)) {
        log_msg("[상태][버그] 메인 스레드가 아닌 곳에서 %s 로 바꾸려 함 — 무시", STATE_NAME[to]);
        return 0;
    }
    int from = atomic_load(&A.state);
    if (!FSM_ALLOWED[from][to]) {
        log_msg("[상태] %s → %s 는 허용되지 않는 전이 — 무시 (%s)", STATE_NAME[from], STATE_NAME[to], why);
        return 0;
    }
    atomic_store(&A.state, to);
    log_msg("[상태] %s → %s (%s)", STATE_NAME[from], STATE_NAME[to], why);
    return 1;
}

static void show_ready(void) { lcd_show(&A.lcd, "System Ready", "Monitoring..."); }

static void show_emergency(void)
{
    int fl = atomic_load(&A.esp.floor);
    char l2[20];
    if (fl) snprintf(l2, sizeof l2, "%dF DANGER!", fl);
    else snprintf(l2, sizeof l2, "?F DANGER!");
    lcd_show(&A.lcd, "!! EMERGENCY !!", l2);
}

/* --- piA로부터 UDP 수신 --- (상태는 건드리지 않고 이벤트만 보냄) */
static void *udp_loop(void *arg)
{
    (void)arg;
    int s = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_port = htons(A.a.port);
    a.sin_addr.s_addr = htonl(INADDR_ANY);
    if (s < 0 || bind(s, (struct sockaddr *)&a, sizeof a) < 0) {
        log_msg("[UDP] 포트 %d 열기 실패: %s — piA 신호를 받을 수 없음", A.a.port, strerror(errno));
        return NULL;
    }
    log_msg("UDP 수신 대기 (포트 %d)", A.a.port);
    char last[1025] = "";
    int has_last = 0;
    while (atomic_load(&A.running)) {
        char buf[1025];
        struct sockaddr_in from;
        socklen_t fl = sizeof from;
        ssize_t n = recvfrom(s, buf, sizeof buf - 1, 0, (struct sockaddr *)&from, &fl);
        if (n < 0) {
            if (errno != EINTR) { log_msg("[UDP] 수신 오류: %s", strerror(errno)); sleep_s(0.1); }
            continue;
        }
        buf[n] = '\0';
        char *value = strip(buf);
        if (!has_last || strcmp(value, last) != 0) {
            char ip[INET_ADDRSTRLEN];
            inet_ntop(AF_INET, &from.sin_addr, ip, sizeof ip);
            log_msg("piA(%s) → %s", ip, value);
            if (strcmp(value, "1") == 0)            /* 0→1 바뀌는 순간에만 반응 */
                evq_push(&A.events, EV_DANGER, "piA");
            snprintf(last, sizeof last, "%s", value);
            has_last = 1;
        }
    }
    return NULL;
}

/* --- piB 터미널 입력 --- (상태는 건드리지 않고 이벤트만 보냄) */
static void *keyboard_loop(void *arg)
{
    (void)arg;
    pthread_mutex_lock(&g_out);
    printf("명령: 1~5/u/d/s/r/l/f/c → ESP32 전달 | e: 비상 해제 | t: 위험 감지 수동 발생 | q: 종료\n");
    fflush(stdout);
    pthread_mutex_unlock(&g_out);
    char buf[256];
    while (fgets(buf, sizeof buf, stdin)) {
        char *cmd = strip(buf);
        if (!*cmd) continue;
        if (strcmp(cmd, "q") == 0) {
            atomic_store(&A.running, 0);
            evq_push(&A.events, EV_QUIT, "키보드");
            return NULL;
        }
        if (strcmp(cmd, "t") == 0) {
            evq_push(&A.events, EV_DANGER, "키보드 t");
        } else if (strcmp(cmd, "e") == 0) {
            esp_send(&A.esp, "e");                   /* ESP32에는 바로 (긴급 큐) */
            evq_push(&A.events, EV_CLEAR, "키보드");  /* 상태 변경은 메인이 판단 */
        } else {
            esp_send(&A.esp, cmd);
        }
    }
    return NULL;
}

/* 확인 중(ALERT)에 들어온 이벤트 처리 — 상태를 바꾸지 않고 기록만 */
static void drain_events_during_alert(void)
{
    Ev ev;
    while (evq_pop(&A.events, &ev, 0)) {
        if (ev.type == EV_DANGER)
            log_msg("이미 ALERT 상태 — 새 감지 무시 (%s)", ev.src);
        else if (ev.type == EV_CLEAR)
            log_msg("확인 중이라 해제할 비상이 없음 — 상태 유지 (ESP32에는 e 전달됨)");
        /* EV_QUIT 는 running=0 으로 이미 반영됨 → 확인 루프가 스스로 끝남 */
    }
}

/* 안내 음성이 나오는 동안 + 끝난 뒤 CONFIRM_WINDOW 초 동안 큰 소리 / 노크 2번을 기다림.
 * - 음성 재생 중: 스피커 소리를 비명으로 착각하지 않도록 높은 기준(mic_db_voice) 사용
 * - 음성 종료 후: 평상시 기준(mic_db) 사용
 * - 확인되는 즉시 음성을 끊고 CONF_VOICE / CONF_KNOCK 반환, 시간이 다 되면 CONF_NONE */
/* [4,5] 실제로 새로 수신한 800-sample PCM 블록만 카운트한다. */
static int loud_block(int *consecutive, double db, double threshold)
{
    if (db > threshold) ++*consecutive;
    else *consecutive = 0;
    return (double)*consecutive * MIC_BLOCK / MIC_RATE >= LOUD_HOLD - 1e-9;
}

static int confirm(Proc *proc, uint64_t cursor, double listen_start)
{
    double base;
    if (!mic_baseline(&A.mic, &base)) base = -60;
    double thr = A.a.has_mic_db ? A.a.mic_db : fmax(-35.0, base + 20);
    double thr_voice = fmax(thr, A.mic_db_voice);
    int loud_n = 0, result = CONF_NONE;
    double voice_end = -1;
    char last_l2[32] = "";
    enum { WAKE_SENSOR=1, WAKE_TIMER, WAKE_PLAYER };
    int ep = epoll_create1(EPOLL_CLOEXEC);
    int timer = timerfd_create(CLOCK_MONOTONIC, TFD_NONBLOCK | TFD_CLOEXEC);
    int player = -1;
    if (ep < 0 || timer < 0 || ep_add(ep, g_sensor_fd, WAKE_SENSOR) < 0 ||
        ep_add(ep, timer, WAKE_TIMER) < 0) {
        log_msg("[오류] 확인 이벤트 초기화 실패: %s", strerror(errno));
        goto done;
    }
    if (proc && proc->pid > 0 && !proc->done) {
        player = child_fd(proc->pid);
        if (player >= 0 && ep_add(ep, player, WAKE_PLAYER) < 0) { close(player); player = -1; }
        if (player < 0) log_msg("[타이밍] pidfd 미지원 — 재생 종료만 50ms 타이머로 확인");
    }
    log_msg("확인 시작 — 소리 기준: 음성 중 %.1f / 음성 후 %.1f dBFS (평소 %.1f), 노크 %d번, 음성 후 %.0f초 대기",
            thr_voice, thr, base, KNOCKS_NEEDED, CONFIRM_WINDOW);
    if (base > thr - 5)
        log_msg("[주의] 평소 소음(%.1f)이 기준(%.1f)에 가까움 — 소음만으로 인정될 수 있음", base, thr);
    if (!atomic_load(&A.mic.ok))
        log_msg("[마이크] 아직 동작하지 않음 — 진동센서로도 확인");

    while (atomic_load(&A.running) && !stopping()) {
        /* 먼저 누적 wake-up 소비. 이후에 들어온 이벤트는 다음 epoll에서 다시 깨운다. */
        fd_drain(g_sensor_fd);
        fd_drain(timer);
        drain_events_during_alert();
        int playing = proc_running(proc);
        double now = mono();
        if (!playing && voice_end < 0) {
            voice_end = now;
            if (player >= 0) { epoll_ctl(ep, EPOLL_CTL_DEL, player, NULL); close(player); player = -1; }
            log_msg("안내 음성 종료 → %.0f초 더 대기", CONFIRM_WINDOW);
        }
        double deadline = voice_end < 0 ? INFINITY : voice_end + CONFIRM_WINDOW;

        /* 새 블록 전체를 한 번에 복사: LCD/스케줄링 중 모인 블록도 누락 없이 판정.
           history가 넘치면 연속성을 알 수 없으므로 이전 누적을 초기화한다. */
        MicSample samples[MIC_HISTORY];
        int lost;
        size_t n = mic_samples(&A.mic, &cursor, samples, &lost);
        if (lost) { loud_n = 0; log_msg("[마이크] 블록 큐 초과 — 연속 음량 판정 초기화"); }
        for (size_t i = 0; i < n; i++) {
            MicSample *s = &samples[i];
            if (s->t < listen_start || s->t > deadline) { loud_n = 0; continue; }
            int in_voice = voice_end < 0 || s->t < voice_end + VOICE_TAIL;
            double cur_thr = in_voice ? thr_voice : thr;
            if (loud_block(&loud_n, s->db, cur_thr)) {
                log_msg("큰 소리 확인 (%.1f dBFS > %.1f%s)", s->db, cur_thr, in_voice ? ", 음성 재생/잔향 중" : "");
                result = CONF_VOICE;
                break;
            }
        }
        if (result != CONF_NONE) break;
        if (!atomic_load(&A.mic.ok)) loud_n = 0;
        double kt = knock_confirmed(A.knock);
        if (kt > 0 && kt >= listen_start && kt <= deadline) {
            log_msg("노크 %d번 이상 확인%s", KNOCKS_NEEDED, playing ? " (음성 재생 중)" : "");
            result = CONF_KNOCK;
            break;
        }
        now = mono();
        if (now >= deadline) break;

        /* 타이머는 절대시각으로 설정해 누적 drift를 방지한다. LCD는 [개선 2] 비동기라 바로 돌아옴. */
        char l2[32];
        double next = 0;
        if (voice_end >= 0) {
            double left = deadline - now;
            int seconds = (int)ceil(left);
            snprintf(l2, sizeof l2, "Shout/Knock2 %2ds", seconds);
            next = deadline - (seconds - 1);
        } else {
            snprintf(l2, sizeof l2, "Shout/Knock x2");
            if (player < 0) next = now + 0.05;  /* 오래된 커널: 재생 종료 확인만 fallback */
        }
        if (timer_at(timer, next) < 0) { log_msg("[오류] 확인 타이머 설정 실패: %s", strerror(errno)); break; }
        if (strcmp(l2, last_l2) != 0) {
            lcd_show(&A.lcd, "Danger detected?", l2);    /* 비동기 — 감지 루프를 멈추지 않음 */
            snprintf(last_l2, sizeof last_l2, "%s", l2);
        }
        if (!atomic_load(&A.running) || stopping()) break;
        struct epoll_event events[3];
        int nr = epoll_wait(ep, events, 3, -1);
        if (nr < 0 && errno != EINTR) { log_msg("[오류] 확인 epoll 실패: %s", strerror(errno)); break; }
    }
done:
    if (player >= 0) close(player);
    if (timer >= 0) close(timer);
    if (ep >= 0) close(ep);
    if (A.knock) atomic_store(&A.knock->verbose, 0);
    if (proc_running(proc)) {
        proc_terminate(proc);
        log_msg("안내 음성 중단");
    }
    return result;
}

/* 비상 중 LCD를 1초마다 다시 그림 (모터 정지·문 열림 잡음으로 글자가 깨져도 1초 안에 복구)
 * 정지할 때까지 최대 15초 동안 ESP32에 'f'로 현재 층을 물어봄 (상태는 읽기만 함) */
static void *emergency_display_loop(void *arg)
{
    int gen = (int)(intptr_t)arg;
    double t0 = mono();
    while (atomic_load(&A.state) == EMERGENCY && atomic_load(&A.emerg_gen) == gen && !stopping()) {
        if (mono() - t0 < 15) esp_send(&A.esp, "f");
        show_emergency();
        sleep_s(1.0);
    }
    return NULL;
}

/* 모든 스레드를 멈추고 깔끔하게 종료 */
static void shutdown_all(int in_emergency)
{
    lcd_show(&A.lcd, "System Stopped", "");
    if (!in_emergency) esp_close(&A.esp);   /* 평상시엔 정지 명령 's' 후 포트 닫기 (비상 중엔 상태 유지) */
    lcd_flush(&A.lcd, 0.5);                 /* 마지막 화면이 실제로 그려질 때까지 */
    atomic_store(&g_stop, 1);
    mic_stop(&A.mic);
    log_msg("종료");
    fflush(stdout);
    _exit(0);
}

static void app_init(void)
{
    atomic_store(&A.state, IDLE);
    atomic_store(&A.running, 1);
    evq_init(&A.events);
    g_sensor_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (g_sensor_fd < 0) {
        log_msg("[오류] 센서 eventfd 생성 실패: %s", strerror(errno));
        exit(1);
    }

    char err[256];
    if (!lcd_open(&A.lcd, err, sizeof err))
        log_msg("[LCD] 초기화 실패 (%s) — 터미널에 대신 표시", err);

    esp_init(&A.esp, A.a.no_esp, A.a.esp_port);

    make_beep(BEEP_WAV);
    set_speaker_volume(A.a.volume);
    log_msg("[스피커] 출력 장치: %s", A.a.speaker_device ? A.a.speaker_device : "기본 장치");
    mic_start(&A.mic, A.a.mic_device);
    A.knock = knock_open(PIN_VIB, A.a.vib_active_low);
    A.mic_db_voice = A.a.has_mic_db_voice ? A.a.mic_db_voice : load_mic_db_voice();
}

/* 위험 신호 하나를 처리 (IDLE 에서만 호출): ALERT → 확인 → EMERGENCY 또는 IDLE */
static void handle_danger(const char *src)
{
    /* 1) 위험 의심 → 안내 음성 재생 시작 (기다리지 않음) + 동시에 감지 시작 */
    double t_sig = mono();
    fsm_set(ALERT, src);
    atomic_store(&A.mic.track_baseline, 0);     /* 안내 음성/비명이 평소 소음으로 섞이지 않게 */
    /* [4,5] 안내 음성 실행 전부터 새 PCM/노크 관측을 시작한다. */
    uint64_t cursor = mic_cursor(&A.mic);
    double listen_start = mono();
    if (A.knock) {
        knock_reset(A.knock);
        atomic_store(&A.knock->verbose, 1);
    }
    Proc proc;
    if (access(A.a.voice, F_OK) == 0) {
        log_msg("위험 의심 신호 수신 → 안내 음성 + 감지 시작");
        proc = play_async(A.a.voice, A.a.speaker_device);
    } else {
        log_msg("위험 의심 신호 수신 → 안내 음성 파일 없음(%s), 경고음 + 감지 시작", A.a.voice);
        proc = play_async(BEEP_WAV, A.a.speaker_device);
    }

    /* 2) 확인 (음성 재생 중 + 음성 끝난 뒤 CONFIRM_WINDOW초) */
    int how = confirm(&proc, cursor, listen_start);
    atomic_store(&A.mic.track_baseline, 1);
    if (g_sigint || !atomic_load(&A.running)) return;
    if (how == CONF_NONE) {
        fsm_set(IDLE, "확인 없음");
        log_msg("음성 후 %.0f초 동안 확인 없음 → 평상시 복귀", CONFIRM_WINDOW);
        show_ready();
        return;
    }

    /* 3) 확인됨 → ESP32 비상을 가장 먼저 (LCD 등은 그 다음, 둘 다 기다리지 않음) */
    double t_conf = mono();
    fsm_set(EMERGENCY, how == CONF_VOICE ? "소리 확인" : "노크 확인");
    log_msg("위험 확정 (%s) → 'w' 긴급 전송", how == CONF_VOICE ? "소리" : "노크");
    log_msg("[타이밍] 신호 → 확정 총 %.2f초", t_conf - t_sig);
    show_emergency();
    if (esp_send_emergency(&A.esp, 3, 1.0))      /* 첫 전송 + 응답 확인, 없으면 재전송 */
        log_msg("ESP32 비상 동작 확인");
    else
        log_msg("[주의] ESP32 비상 응답을 확인하지 못함 — 연결/출력 확인");
    int gen = atomic_fetch_add(&A.emerg_gen, 1) + 1;
    start_thread(emergency_display_loop, (void *)(intptr_t)gen);
    log_msg("해제하려면 e 입력");
}

static void app_run(void)
{
    A.main_tid = pthread_self();
    start_thread(udp_loop, NULL);
    start_thread(keyboard_loop, NULL);
    show_ready();
    while (atomic_load(&A.running) && !g_sigint) {
        Ev ev;
        if (!evq_pop(&A.events, &ev, 0.2)) continue;
        int st = atomic_load(&A.state);
        switch (ev.type) {
        case EV_QUIT:
            break;                                   /* running=0 → 루프 종료 */
        case EV_CLEAR:
            if (st == EMERGENCY) {
                fsm_set(IDLE, "e 입력 — 비상 해제");
                show_ready();
            } else {
                log_msg("%s 상태라 해제할 비상이 없음 — 상태 유지", STATE_NAME[st]);
            }
            break;
        case EV_DANGER:
            if (st != IDLE) log_msg("이미 %s 상태 — 새 감지 무시 (%s)", STATE_NAME[st], ev.src);
            else handle_danger(ev.src);
            break;
        default:
            log_msg("알 수 없는 이벤트 %d (%s)", ev.type, ev.src);
        }
    }
    shutdown_all(atomic_load(&A.state) == EMERGENCY);
}

/* ---------------- 보정 모드 ----------------
 * 안내 음성을 한 번 재생하면서 마이크에 들어오는 스피커 소리 크기를 측정 → 음성 중 기준값 저장
 * (조용한 상태에서 실행, 재생되는 동안 말하거나 벽을 치지 말 것) */
static void json_str(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') fputc('\\', f);
        fputc(*s, f);
    }
    fputc('"', f);
}

static void calibrate(void)
{
    set_speaker_volume(A.a.volume);
    const char *path = A.a.voice;
    if (access(path, F_OK) != 0) {
        make_beep(BEEP_WAV);
        log_msg("[보정] 안내 음성 파일 없음(%s) — 경고음으로 측정", A.a.voice);
        path = BEEP_WAV;
    }
    Mic *mic = &A.mic;
    mic_start(mic, A.a.mic_device);
    Knock *knock = knock_open(PIN_VIB, A.a.vib_active_low);
    log_msg("[보정] 평소 소음 측정 2초 — 조용히 있어 주세요");
    sleep_s(2);
    double base = -100;
    if (!atomic_load(&mic->ok) || !mic_baseline(mic, &base)) {
        log_msg("[보정] 마이크가 동작하지 않음 — --mic-device 확인");
        atomic_store(&g_stop, 1); mic_stop(mic); fflush(stdout); _exit(1);
    }
    log_msg("[보정] 평소 소음 %.1f dBFS → 안내 음성 재생하며 측정 (말하거나 치지 마세요)", base);
    if (knock) { knock_reset(knock); atomic_store(&knock->verbose, 1); }
    Proc proc = play_async(path, A.a.speaker_device);
    size_t cap = 1024, n = 0;
    double *levels = malloc(cap * sizeof *levels);
    while (proc_running(&proc) && !g_sigint) {
        if (n == cap) levels = realloc(levels, (cap *= 2) * sizeof *levels);
        levels[n++] = mic_db(mic);
        sleep_s(0.05);
    }
    double t_end = mono();
    while (mono() - t_end < VOICE_TAIL) {           /* 잔향까지 */
        if (n == cap) levels = realloc(levels, (cap *= 2) * sizeof *levels);
        levels[n++] = mic_db(mic);
        sleep_s(0.05);
    }
    if (g_sigint) { proc_terminate(&proc); atomic_store(&g_stop, 1); mic_stop(mic); log_msg("[보정] 취소"); _exit(1); }
    size_t hold = (size_t)(LOUD_HOLD / 0.05);
    if (hold < 1) hold = 1;
    /* 0.2초 이상 '계속' 넘어야 인정되므로, 0.2초 구간의 최솟값 중 최대 = 오인정될 수 있는 최대 크기 */
    double sustained = -100, peak = -100;
    if (n) {
        size_t windows = n >= hold ? n - hold + 1 : 1;
        sustained = -1e9;
        for (size_t i = 0; i < windows; i++) {
            double mn = 1e9;
            for (size_t j = i; j < i + hold && j < n; j++) if (levels[j] < mn) mn = levels[j];
            if (mn > sustained) sustained = mn;
        }
        for (size_t i = 0; i < n; i++) if (levels[i] > peak) peak = levels[i];
    }
    free(levels);
    double thr_voice = fmax(MIC_DB, sustained + 6);
    int knocks = knock ? atomic_load(&knock->count) : 0;
    FILE *f = fopen(g_calib_file, "w");
    if (!f) {
        log_msg("[보정] %s 저장 실패: %s", g_calib_file, strerror(errno));
    } else {
        char date[32];
        time_t t = time(NULL);
        struct tm tm;
        localtime_r(&t, &tm);
        strftime(date, sizeof date, "%Y-%m-%d %H:%M", &tm);
        fprintf(f, "{\n  \"mic_db_voice\": %.1f,\n  \"speaker_sustained\": %.1f,\n  \"speaker_peak\": %.1f,\n"
                   "  \"baseline\": %.1f,\n  \"volume\": %d,\n  \"voice\": ",
                round(thr_voice * 10) / 10, round(sustained * 10) / 10, round(peak * 10) / 10,
                round(base * 10) / 10, A.a.volume);
        json_str(f, path);
        fprintf(f, ",\n  \"knocks_during_voice\": %d,\n  \"date\": \"%s\"\n}", knocks, date);
        fclose(f);
    }
    printf("\n");
    log_msg("[보정] 스피커 소리(마이크 기준): 지속 %.1f / 순간 최대 %.1f dBFS", sustained, peak);
    log_msg("[보정] 음성 재생 중 기준 → %.1f dBFS  (지속 크기 + 6dB) — %s 저장", thr_voice, g_calib_file);
    if (thr_voice > -10)
        log_msg("[보정][주의] 기준이 매우 높음 — 음성 중에는 비명이 묻힐 수 있음. "
                "마이크를 스피커에서 멀리 두거나 볼륨을 낮추세요 (음성 후 3초는 평소 기준으로 감지됨)");
    if (knocks)
        log_msg("[보정][주의] 음성 재생 중 진동센서가 노크 %d번 감지 — "
                "스피커 진동이 센서에 전달됨. 스피커와 센서를 떨어뜨리세요", knocks);
    atomic_store(&g_stop, 1); mic_stop(mic); fflush(stdout); _exit(0);
}

/* ---------------- 점검 모드 ----------------
 * 센서 점검: LCD 글자, 스피커, 그 뒤로 마이크 음량과 진동 감지를 계속 표시 */
static void test_mode(void)
{
    char err[256];
    if (lcd_open(&A.lcd, err, sizeof err)) {
        lcd_show(&A.lcd, "LCD TEST 123", "Hello piB!");
        log_msg("[LCD] 'LCD TEST 123 / Hello piB!' 표시 — 안 보이면 가변저항(명암) 조절");
    } else {
        log_msg("[LCD] 초기화 실패: %s", err);
    }
    make_beep(BEEP_WAV);
    set_speaker_volume(A.a.volume);
    log_msg("[스피커] 출력 장치: %s", A.a.speaker_device ? A.a.speaker_device : "기본 장치");
    if (access(A.a.voice, F_OK) == 0) {
        log_msg("[스피커] 안내 음성 재생: %s", A.a.voice);
        play(A.a.voice, A.a.speaker_device);
    } else {
        log_msg("[스피커] 안내 음성 파일 없음 (%s) — 대신 경고음 3번 재생", A.a.voice);
        play(BEEP_WAV, A.a.speaker_device);
    }
    mic_start(&A.mic, A.a.mic_device);
    Knock *knock = knock_open(PIN_VIB, A.a.vib_active_low);
    if (knock) atomic_store(&knock->verbose, 1);
    log_msg("마이크 음량 / 진동 감지 표시 중 (Ctrl+C 종료) — 소리 지르기, 벽 두드리기를 해보세요");
    while (!g_sigint) {
        double db = mic_db(&A.mic);
        int nb = (int)((db + 60) / 2);
        if (nb < 0) nb = 0;
        if (nb > 60) nb = 60;
        char bar[64];
        memset(bar, '#', nb);
        bar[nb] = '\0';
        int raw = knock ? gpio_get(knock->fd) : -1;  /* [6] GPIO ioctl은 출력 Lock 밖 */
        pthread_mutex_lock(&g_out);
        if (knock)
            printf("\r  마이크 %6.1f dBFS %-30s | 진동핀 %d | 펄스 %ld | 노크 %d  ", db, bar,
                   raw, atomic_load(&knock->total_pulses), atomic_load(&knock->count));
        else
            printf("\r  마이크 %6.1f dBFS %-30s | 진동센서 없음  ", db, bar);
        fflush(stdout);
        pthread_mutex_unlock(&g_out);
        sleep_s(0.1);
    }
    printf("\n");
    atomic_store(&g_stop, 1);
    mic_stop(&A.mic);
    log_msg("종료");
    fflush(stdout);
    _exit(0);
}

/* ---------------- 시작 ---------------- */
static void on_signal(int sig)
{
    (void)sig;
    int saved = errno;
    g_sigint = 1;
    fd_notify(g_sensor_fd);         /* write는 async-signal-safe, Mutex 사용 금지 */
    errno = saved;
}

static void usage(const char *prog)
{
    printf("사용법: %s [옵션]\n"
           "  --port N             piA 신호 수신 UDP 포트 (기본 %d)\n"
           "  --esp-port PATH      ESP32 시리얼 포트 (기본: 자동 탐색)\n"
           "  --no-esp             ESP32 없이 실행\n"
           "  --mic-device DEV     arecord 장치 (기본: 첫 번째 녹음 장치 자동 선택, 예: plughw:2,0)\n"
           "  --speaker-device DEV aplay 장치 (기본: USB 스피커 %s 자동 선택)\n"
           "  --volume N           스피커 볼륨(%%) (기본 %d)\n"
           "  --voice FILE         위험 의심 시 재생할 안내 음성 wav 파일 (기본 voice_ko.wav)\n"
           "  --mic-db X           큰 소리 기준(dBFS) (기본 %.1f)\n"
           "  --mic-db-voice X     안내 음성 재생 중 큰 소리 기준(dBFS) (기본: mic_calib.json 보정값 또는 %.0f)\n"
           "  --calibrate          안내 음성을 재생하며 스피커 소리 크기를 측정해 '음성 중 기준'을 저장\n"
           "  --mic-auto           고정 기준 대신 평소 소음+20dB(최소 -35)로 자동 설정\n"
           "  --vib-active-low     진동 시 DO가 LOW가 되는 모듈이면 사용\n"
           "  --test               센서 점검 모드\n",
           prog, UDP_PORT, SPEAKER_CARD, SPEAKER_VOLUME, MIC_DB, MIC_DB_VOICE_DEFAULT);
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_signal;
    sa.sa_flags = SA_RESTART;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    /* mic_calib.json 은 실행 파일과 같은 폴더 */
    char exe[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n > 0) {
        exe[n] = '\0';
        char *slash = strrchr(exe, '/');
        if (slash) *slash = '\0';
        snprintf(g_calib_file, sizeof g_calib_file, "%s/mic_calib.json", exe);
    } else {
        snprintf(g_calib_file, sizeof g_calib_file, "mic_calib.json");
    }

    Args *a = &A.a;
    a->port = UDP_PORT;
    a->volume = SPEAKER_VOLUME;
    a->voice = "voice_ko.wav";
    a->has_mic_db = 1;
    a->mic_db = MIC_DB;
    int mic_given = 0, spk_given = 0;

    enum { O_PORT = 1000, O_ESP, O_NOESP, O_MIC, O_SPK, O_VOL, O_VOICE, O_MICDB, O_MICDBV,
           O_CAL, O_AUTO, O_VIBLOW, O_TEST };
    static struct option opts[] = {
        {"port", required_argument, 0, O_PORT},
        {"esp-port", required_argument, 0, O_ESP},
        {"no-esp", no_argument, 0, O_NOESP},
        {"mic-device", required_argument, 0, O_MIC},
        {"speaker-device", required_argument, 0, O_SPK},
        {"volume", required_argument, 0, O_VOL},
        {"voice", required_argument, 0, O_VOICE},
        {"mic-db", required_argument, 0, O_MICDB},
        {"mic-db-voice", required_argument, 0, O_MICDBV},
        {"calibrate", no_argument, 0, O_CAL},
        {"mic-auto", no_argument, 0, O_AUTO},
        {"vib-active-low", no_argument, 0, O_VIBLOW},
        {"test", no_argument, 0, O_TEST},
        {"help", no_argument, 0, 'h'},
        {0, 0, 0, 0}};
    int c;
    while ((c = getopt_long(argc, argv, "h", opts, NULL)) != -1) {
        switch (c) {
        case O_PORT:   a->port = atoi(optarg); break;
        case O_ESP:    a->esp_port = optarg; break;
        case O_NOESP:  a->no_esp = 1; break;
        case O_MIC:    a->mic_device = optarg; mic_given = 1; break;
        case O_SPK:    a->speaker_device = optarg; spk_given = 1; break;
        case O_VOL:    a->volume = atoi(optarg); break;
        case O_VOICE:  a->voice = optarg; break;
        case O_MICDB:  a->mic_db = atof(optarg); a->has_mic_db = 1; break;
        case O_MICDBV: a->mic_db_voice = atof(optarg); a->has_mic_db_voice = 1; break;
        case O_CAL:    a->calibrate = 1; break;
        case O_AUTO:   a->mic_auto = 1; break;
        case O_VIBLOW: a->vib_active_low = 1; break;
        case O_TEST:   a->test = 1; break;
        case 'h':      usage(argv[0]); return 0;
        default:       usage(argv[0]); return 2;
        }
    }
    if (!mic_given) a->mic_device = mic_device_default();
    if (!spk_given) a->speaker_device = speaker_device_default();
    if (a->mic_auto) a->has_mic_db = 0;

    if (a->calibrate) calibrate();
    else if (a->test) test_mode();
    else { app_init(); app_run(); }
    return 0;
}