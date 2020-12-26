#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "common.h"
#include "neural_net.h"
#include "breakout.h"

void logic_gate_test(void) {
	struct training_set *set;
	struct neural_net *net;
	int epochs = 10000;
	double learning_rate = 0.7;
	int inputs = 2;
	int outputs = 1;
	int hidden_layers = 1;
	int neurons_per_layer = 2;

	printf("%d epochs with learning rate %f\n", epochs, learning_rate);
	net = init_neural_net(inputs, outputs, hidden_layers,
				neurons_per_layer);
	set = init_training_set(net, 4);
	for (int i = 0; i < 2; i++)
	for (int j = 0; j < 2; j++) {
		int z = i ^ j;
		set->entries[i * 2 + j].inputs[0] = (double)i;
		set->entries[i * 2 + j].inputs[1] = (double)j;
		set->entries[i * 2 + j].outputs[0] = (double)z;
	}

	for (int i = 0; i < 4; i++)  {
		printf("%f | %f = %f\n", set->entries[i].inputs[0],
						set->entries[i].inputs[1],
						set->entries[i].outputs[0]);
	}

	train(net, set, epochs, learning_rate);
	test_training_set(net, set);
	dump_neural_net(net);

	deinit_training_set(set);
	deinit_neural_net(net);
}

static void breakout(void) {
	struct breakout *brk = breakout_init();
	brk->human_input = 1;
	int score = 0;
	while (1) {
		int ret = breakout_run(brk);
		score = breakout_get_score(brk);
		if (!ret) {
			breakout_reset(brk);
			printf("GAME OVER! Score: %d\n", score);
			score = 0;
		}
		if (ret < 0)
			break;
	}
	breakout_deinit(brk);
}

int main(int argc, char **argv) {
	breakout();
}
