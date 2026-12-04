/*
 * common.h — 모든 모듈이 같이 쓰는 도구
 *   종료 신호, 시간, 로그, 스레드, Event(threading.Event), 이벤트 큐(EvQueue + eventfd), 외부 프로그램 실행(Proc, pidfd)
 * 각 .c 파일은 이 헤더를 가장 먼저 include 할 것 (_GNU_SOURCE 때문)
 */
#ifndef PIB_COMMON_H
#define PIB_COMMON_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stddef.h>
#include <sys/types.h>
#include <time.h>

/* 종료 신호 — 모든 스레드가 보고 조용히 끝남 */
extern atomic_int g_stop;
extern volatile sig_atomic_t g_sigint;   /* Ctrl+C */
extern volatile int g_wake_fd;           /* Ctrl+C 때 깨울 eventfd (-1 = 없음) — orchestrator 가 이벤트 큐의 fd 로 설정 */
void wake_from_signal(void);             /* 시그널 핸들러에서 호출 (async-signal-safe) */
extern pthread_mutex_t g_out;            /* 화면 출력 잠금 */

int stopping(void);
double mono(void);                        /* 단조 시계(초) */
void sleep_s(double s);
void log_msg(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
char *strip(char *s);
void start_thread(void *(*fn)(void *), void *arg);

/* 조건 변수 공통 도구 (Event, 이벤트 큐, LCD 스레드가 같이 씀) */
void cond_init_mono(pthread_cond_t *c);           /* 단조 시계 기준 조건 변수 (시스템 시간이 바뀌어도 영향 없음) */
struct timespec deadline_after(double timeout);   /* 지금부터 timeout 초 뒤 (pthread_cond_timedwait 용) */

/* threading.Event 와 같은 것 */
typedef struct {
    pthread_mutex_t m;
    pthread_cond_t c;
    int flag;
} Event;

void ev_init(Event *e);
void ev_set(Event *e);
void ev_clear(Event *e);
int ev_wait(Event *e, double timeout);

/* 이벤트 큐 — 여러 스레드가 넣고(evq_push), 한 스레드(orchestrator)만 꺼냄(evq_pop)
 *   Event(깃발 하나)와 달리 "무엇이 · 어디서 · 몇 번" 왔는지가 들어온 순서대로 남음
 *   넣을 때마다 eventfd 도 깨움 → 꺼내는 쪽은 epoll 로 다른 fd(음성 종료 등)와 함께 기다릴 수 있음 */
#define EVQ_CAP 32
#define EV_ARG_LEN 16

typedef struct {
    int type;                   /* 이벤트 종류 (뜻은 꺼내는 쪽이 정함) */
    const char *src;            /* 보낸 곳 — 문자열 상수만 (예: "piA", "키보드") */
    char arg[EV_ARG_LEN];       /* 추가 정보 (예: ESP32로 보낼 명령) */
} EvMsg;

typedef struct {
    pthread_mutex_t m;
    pthread_cond_t c;
    EvMsg buf[EVQ_CAP];         /* 원형 버퍼 */
    int head, count;
    int efd;                    /* eventfd — 이벤트가 들어오면 읽을 수 있는 상태가 됨 (epoll 등록용) */
} EvQueue;

void evq_init(EvQueue *q);
int evq_push(EvQueue *q, int type, const char *src, const char *arg); /* 성공 1, 가득 차면 0 */
int evq_pop(EvQueue *q, EvMsg *out, double timeout);                  /* 꺼냈으면 1 (timeout 0 = 기다리지 않음) */
int evq_fd(EvQueue *q);                                               /* epoll 에 등록할 eventfd */
void evq_clear_fd(EvQueue *q);                                        /* eventfd 알림 지우기 (깨어난 뒤, 꺼내기 전에 호출) */

/* 외부 프로그램 실행 (subprocess 대신) */
pid_t spawn(char *const argv[], int out_fd, int err_fd, int new_session);
int run_capture(char *const argv[], char *buf, size_t size, double timeout);
int pidfd_of(pid_t pid);         /* 프로세스가 끝나면 읽을 수 있게 되는 fd (리눅스 5.3+). 지원 안 되면 -1 */

/* 백그라운드 프로세스 (Popen 대신) */
typedef struct { pid_t pid; int done; } Proc;
int proc_running(Proc *p);
void proc_terminate(Proc *p);

#endif
