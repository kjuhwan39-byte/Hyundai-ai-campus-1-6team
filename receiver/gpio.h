/*
 * gpio.h — 리눅스 GPIO 문자 장치(/dev/gpiochip*) v2 직접 사용 (라이브러리 불필요)
 * knock(진동센서)과 reporter(LCD)가 같이 씀
 */
#ifndef PIB_GPIO_H
#define PIB_GPIO_H

#include <stddef.h>
#include <stdint.h>
#include <linux/gpio.h>

/* 성공 시 라인 fd, 실패 시 -1 (err 에 이유) */
int gpio_request(int pin, uint64_t flags, char *err, size_t errn);
void gpio_set(int fd, int v);
int gpio_get(int fd);              /* 0/1, 실패 시 -1 */

#endif
