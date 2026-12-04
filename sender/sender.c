/*
 * [piA] state_sender (C 버전)
 * 평소엔 계속 "0" 을 UDP로 보내다가, 키보드로 1 을 누르면 잠깐 "1" 을 보내고 다시 "0" 으로 돌아감
 *
 * - 1 을 누르면 PULSE 시간(기본 0.5초) 동안 "1" 을 여러 번 보냄 (UDP 패킷 하나가 유실돼도 전달되도록)
 * - 그 뒤 자동으로 "0" 으로 복귀 → 다시 1 을 누르면 또 보냄
 * - piB 는 0→1 로 바뀌는 순간에만 반응하므로 여러 번 받아도 한 번만 처리됨
 *
 * 키 조작 (Enter 필요 없음):
 *   1  → "1" 전송 후 자동으로 "0" 복귀
 *   q  → 종료
 *
 * 빌드: gcc -O2 -Wall -o state_sender state_sender.c -lpthread
 * 사용법:
 *   ./state_sender 192.168.0.22            # 0.1초마다 전송 (기본 포트 5005)
 *   ./state_sender 192.168.0.22 -p 1.0     # 1을 1초 동안 보냄
 *   ./state_sender 192.168.0.22 --port 5005 -i 0.1
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <getopt.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

static atomic_llong pulse_until_ns = 0;   /* 이 시각까지는 "1" 전송 */
static long long pulse_len_ns = 500000000LL;
static atomic_int running = 1;
static volatile sig_atomic_t got_sigint = 0;

static struct termios old_tio;
static int tio_saved = 0;

static long long now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static void on_key(int ch)
{
    if (ch == '1')
        atomic_store(&pulse_until_ns, now_ns() + pulse_len_ns);
    else if (tolower(ch) == 'q')
        atomic_store(&running, 0);
}

/* 키 입력 처리. 터미널이면 Enter 없이 바로 반응 */
static void *read_keys(void *arg)
{
    (void)arg;
    if (isatty(STDIN_FILENO)) {
        struct termios t;
        tcgetattr(STDIN_FILENO, &old_tio);
        tio_saved = 1;
        t = old_tio;
        t.c_lflag &= ~(ICANON | ECHO);     /* 한 글자씩 즉시 읽기 (Python의 tty.setcbreak) */
        t.c_cc[VMIN] = 1;
        t.c_cc[VTIME] = 0;
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &t);
        while (atomic_load(&running)) {
            char ch;
            ssize_t n = read(STDIN_FILENO, &ch, 1);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            on_key(ch);
        }
    } else {                                /* 파이프 입력 등 터미널이 아닐 때: 줄 단위 */
        char line[256];
        while (fgets(line, sizeof line, stdin)) {
            char *p = line;
            while (*p && isspace((unsigned char)*p)) p++;
            if (*p) on_key(*p);
            if (!atomic_load(&running)) return NULL;
        }
        atomic_store(&running, 0);
    }
    return NULL;
}

static void restore_terminal(void)
{
    if (tio_saved) tcsetattr(STDIN_FILENO, TCSADRAIN, &old_tio);
}

static void on_sigint(int sig) { (void)sig; got_sigint = 1; }

static void usage(const char *prog)
{
    printf("사용법: %s IP [--port N] [-i 전송간격초] [-p 1을보내는시간초]\n"
           "  IP            받는 쪽 파이(piB) IP\n"
           "  --port N      포트 (기본 5005)\n"
           "  -i, --interval  전송 간격(초) (기본 0.1)\n"
           "  -p, --pulse     1을 보내는 시간(초) (기본 0.5)\n", prog);
}

int main(int argc, char **argv)
{
    int port = 5005;
    double interval = 0.1, pulse = 0.5;
    static struct option opts[] = {
        {"port", required_argument, 0, 'P'},
        {"interval", required_argument, 0, 'i'},
        {"pulse", required_argument, 0, 'p'},
        {"help", no_argument, 0, 'h'},
        {0, 0, 0, 0}};
    int c;
    while ((c = getopt_long(argc, argv, "i:p:h", opts, NULL)) != -1) {
        switch (c) {
        case 'P': port = atoi(optarg); break;
        case 'i': interval = atof(optarg); break;
        case 'p': pulse = atof(optarg); break;
        case 'h': usage(argv[0]); return 0;
        default:  usage(argv[0]); return 2;
        }
    }
    if (optind >= argc) { usage(argv[0]); return 2; }
    const char *ip = argv[optind];
    pulse_len_ns = (long long)(pulse * 1e9);

    struct sockaddr_in dst;
    memset(&dst, 0, sizeof dst);
    dst.sin_family = AF_INET;
    dst.sin_port = htons(port);
    if (inet_pton(AF_INET, ip, &dst.sin_addr) != 1) {
        fprintf(stderr, "IP 주소 형식이 잘못됨: %s (예: 192.168.0.22)\n", ip);
        return 2;
    }
    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock < 0) { perror("소켓 생성 실패"); return 1; }

    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sigint;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    pthread_t th;
    pthread_create(&th, NULL, read_keys, NULL);
    pthread_detach(th);
    printf("%s:%d 로 '0' 전송 중 — 1: 위험 신호 보내기, q: 종료\n", ip, port);
    fflush(stdout);

    char last = 0;
    struct timespec gap = {(time_t)interval, (long)((interval - (time_t)interval) * 1e9)};
    while (atomic_load(&running) && !got_sigint) {
        char state = now_ns() < atomic_load(&pulse_until_ns) ? '1' : '0';
        if (sendto(sock, &state, 1, 0, (struct sockaddr *)&dst, sizeof dst) < 0)
            perror("전송 실패");
        if (state != last) {
            char ts[16];
            time_t t = time(NULL);
            struct tm tm;
            localtime_r(&t, &tm);
            strftime(ts, sizeof ts, "%H:%M:%S", &tm);
            printf("  [%s] 전송 값: %c%s\n", ts, state, state == '1' ? "  ← 위험 신호!" : "");
            fflush(stdout);
            last = state;
        }
        nanosleep(&gap, NULL);              /* Ctrl+C 가 오면 바로 깨어남 */
    }
    atomic_store(&running, 0);
    restore_terminal();                     /* 터미널 설정 원래대로 (안 하면 글자가 안 보임) */
    printf("종료\n");
    return 0;
}
