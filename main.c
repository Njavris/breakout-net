#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "common.h"
#include "neural_net.h"

struct training_set *init_logic_gate_set(struct neural_net *net) {
	struct training_set *set = init_training_set(net, 4);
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
	return set;
}

int main(int argc, char **argv) {
	int epochs = 10000;
	double learning_rate = 0.7;
	struct training_set *set;
	struct neural_net *net;
	int inputs = 2;
	int outputs = 1;
	int hidden_layers = 1;
	int neurons_per_layer = 2;

	if (argc >= 2)
		epochs = atoi(argv[1]);
	if (argc >= 3)
		learning_rate = atof(argv[2]);

	printf("%d epochs with learning rate %f\n", epochs, learning_rate);

	net = init_neural_net(inputs, outputs, hidden_layers, neurons_per_layer);
	set = init_logic_gate_set(net);

	train(net, set, epochs, learning_rate);
	test_training_set(net, set);
	dump_neural_net(net);

	deinit_training_set(set);
	deinit_neural_net(net);
}
