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

int stopping(void);
double mono(void);                        /* 단조 시계(초) */
void sleep_s(double s);

/* 로그 (비동기) — 화면 출력은 모두 이 함수들로만 (printf 로 직접 출력하지 말 것)
 *   [로그를 남기는 스레드들] log_msg / log_raw ──▶ [로그 큐 (링 버퍼)] ──▶ [로그 스레드] ──▶ 화면
 *   - 남기는 쪽은 문자열을 만들어 큐에 넣고 바로 돌아옴 (출력 장치를 기다리지 않음)
 *   - 큐가 가득 차면 기다리지 않고 버림 → 로그 스레드가 "N줄 누락" 을 한 줄 남김
 *   - log_start() 전이나 --sync-log 이면 예전처럼 바로 출력 (동기)
 *   - 시그널 핸들러 안에서는 부르지 말 것 (잠금과 엉켜 멈출 수 있음) */
void log_start(int sync_mode);            /* 로그 스레드 시작 (main 에서 한 번). sync_mode=1 이면 동기 출력 유지 */
void log_msg(const char *fmt, ...) __attribute__((format(printf, 1, 2)));   /* "[시:분:초] 내용" + 줄바꿈 */
void log_raw(const char *fmt, ...) __attribute__((format(printf, 1, 2)));   /* 시각 · 줄바꿈 없이 그대로 (ESP 수신 줄, 메뉴, --test 표시) */
int log_flush(double timeout);            /* 큐에 남은 로그가 다 출력될 때까지 대기. 다 나갔으면 1 — _exit 전에 반드시 호출 */

char *strip(char *s);
void start_thread(void *(*fn)(void *), void *arg);  /* 배치 없이 시작 (= start_task(fn, arg, TASK_NONE)) */

/* 작업 배치 (개선 ⑧ 우선순위 + ⑨ CPU 코어 분리) — 작업마다의 코어 · 우선순위 표는 config.h 의 TASKS
 *   스레드     : start_task()   — 스레드가 시작하자마자 자기 자신을 표대로 설정
 *   main 스레드 : task_apply_self(TASK_ORCH) — main() 에서 직접
 *   외부 프로그램: spawn_task()   — fork 직후 자식에서 설정한 뒤 exec (자식은 부모의 코어 · 우선순위를 물려받기 때문)
 *   "느려도 멈추지 않게": 코어가 없거나 권한이 없으면 경고만 남기고 그 설정 없이 계속 동작 */
void task_init(int enabled);                 /* main 에서 한 번, 다른 스레드를 만들기 전에. enabled=0 (--no-rt) 이면 이름만 붙임 */
void task_apply_self(int task);              /* 부른 스레드를 표대로 설정: 이름 · 코어 · FIFO 또는 nice */
int start_task(void *(*fn)(void *), void *arg, int task);   /* 스레드 시작 + 배치. 성공 1 */
pid_t spawn_task(char *const argv[], int out_fd, int err_fd, int new_session, int task);   /* 외부 프로그램 실행 + 배치 */
void mutex_init_pi(pthread_mutex_t *m);      /* 우선순위 상속 mutex — 실시간 스레드와 일반 스레드가 같이 쓰는 잠금용 */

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
pid_t spawn(char *const argv[], int out_fd, int err_fd, int new_session);   /* = spawn_task(..., TASK_NONE) */
int run_capture(char *const argv[], char *buf, size_t size, double timeout);
int pidfd_of(pid_t pid);         /* 프로세스가 끝나면 읽을 수 있게 되는 fd (리눅스 5.3+). 지원 안 되면 -1 */

/* 백그라운드 프로세스 (Popen 대신) */
typedef struct { pid_t pid; int done; } Proc;
int proc_running(Proc *p);
void proc_terminate(Proc *p);

#endif