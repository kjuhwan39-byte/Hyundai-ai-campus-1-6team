/* gpio.c — GPIO 문자 장치 v2 */
#include "common.h"
#include "gpio.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <sys/ioctl.h>

static int g_chip_fd = -2;
static pthread_mutex_t g_chip_m = PTHREAD_MUTEX_INITIALIZER;

static int gpio_chip(void)
{
    pthread_mutex_lock(&g_chip_m);
    if (g_chip_fd != -2) { pthread_mutex_unlock(&g_chip_m); return g_chip_fd; }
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
            pthread_mutex_unlock(&g_chip_m);
            return fd;
        }
        if (fallback < 0) fallback = fd; else close(fd);
    }
    g_chip_fd = fallback;
    pthread_mutex_unlock(&g_chip_m);
    return fallback;
}

int gpio_request(int pin, uint64_t flags, char *err, size_t errn)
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

void gpio_set(int fd, int v)
{
    struct gpio_v2_line_values lv = {.bits = v ? 1 : 0, .mask = 1};
    ioctl(fd, GPIO_V2_LINE_SET_VALUES_IOCTL, &lv);
}

int gpio_get(int fd)
{
    struct gpio_v2_line_values lv = {.bits = 0, .mask = 1};
    if (ioctl(fd, GPIO_V2_LINE_GET_VALUES_IOCTL, &lv) < 0) return -1;
    return (int)(lv.bits & 1);
}
