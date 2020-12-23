PROJECT:=neuralnet
CC?=gcc
CFLAGS+=-lm -O3 -I.
SRC:=	main.c neural_net.c

all:
	mkdir -p bin
	$(CC) $(CFLAGS) $(SRC) -o bin/$(PROJECT)

clean:
	rm -rf bin


