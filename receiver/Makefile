# piB 빌드:  make        정리:  make clean
CC      = gcc
CFLAGS  = -O2 -Wall -D_GNU_SOURCE
LDLIBS  = -lpthread -lm

SRCS = main.c orchestrator.c receiver.c knock.c audio.c voice.c reporter.c \
       serial_bridge.c gpio.c common.c tools.c
OBJS = $(SRCS:.c=.o)

piB_main: $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDLIBS)

%.o: %.c *.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) piB_main

.PHONY: clean
