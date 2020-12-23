#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "common.h"
#include "neural_net.h"

void init_logic_gate_set(struct training_set *set) {
	for (int i = 0; i < 2; i++)
	for (int j = 0; j < 2; j++)
	for (int k = 0; k < 2; k++) {
		int z = i && j || k;
		set->entries[(i * 2 + j) * 2 + k].inputs[0] = (double)i;
		set->entries[(i * 2 + j) * 2 + k].inputs[1] = (double)j;
		set->entries[(i * 2 + j) * 2 + k].inputs[2] = (double)k;
		set->entries[(i * 2 + j) * 2 + k].outputs[0] = (double)z;
	}

	for (int i = 0; i < 8; i++)  {
		printf("%f | %f | %f = %f\n", set->entries[i].inputs[0],
						set->entries[i].inputs[1],
						set->entries[i].inputs[2],
						set->entries[i].outputs[0]);
	}
}

int main(int argc, char **argv) {
	int epochs = 10000000;
	double learning_rate = 0.1;
	struct training_set *set;
	struct neural_net *net;
	if (argc >= 2)
		epochs = atoi(argv[1]);
	if (argc >= 3)
		learning_rate = atof(argv[2]);

	printf("%d epochs with learning rate %f\n", epochs, learning_rate);

	net = init_neural_net(3, 1, 2, 5);
	set = init_training_set(net, 8);
	init_logic_gate_set(set);

	train(net, set, epochs, learning_rate);
	test_training_set(net, set);
	dump_neural_net(net);

	deinit_training_set(set);
	deinit_neural_net(net);
}
