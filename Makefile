PROJECT:=neuralnet
CC?=gcc
CFLAGS+=-lm -lpthread $(shell pkg-config --cflags --libs sdl2) -O3
SRC:=main.c neural_net.c breakout.c qlearning.c

all:
	mkdir -p bin
	$(CC) $(CFLAGS) $(SRC) -o bin/$(PROJECT)

clean:
	rm -rf bin


