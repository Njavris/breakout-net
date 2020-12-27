#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

#include "common.h"
#include "neural_net.h"
#include "breakout.h"
#include "qlearning.h"

void logic_gate_test(int relu) {
	struct training_set *set;
	struct neural_net *net;
	int epochs = 10000;
	double learning_rate = 0.7;
	int inputs = 2;
	int outputs = 1;
	int hidden_layers = 1;
	int neurons_per_layer = 2;

	if (relu)
		learning_rate = 0.1;

	printf("%d epochs with learning rate %f\n", epochs, learning_rate);
	net = init_neural_net(inputs, outputs, hidden_layers,
				neurons_per_layer);
	if (relu)
		set_relu(net);
	else
		set_sigmoid(net);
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
	struct breakout *brk = init_breakout();
//	brk->human_input = 1;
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
	deinit_breakout(brk);
}

void deep_q_learn(void) {
	int nr_episodes = 10000000;
	int max_steps_per_episode = 100000;
	int num_experiences = 500;
	int batch_size = 250;
	int target_net_delay = 1000;
	double learning_rate = 0.001f;
	double gamma = 0.75f;
	double exploration_rate = 1.0f;
	double min_exploration_rate = 0.01f;
	double max_exploration_rate = 1.0f;
	double exploration_decay_rate = 0.0001f;
	struct experience *curr, *next = NULL;

	struct breakout *brk = init_breakout();
	int screen_sz = breakout_get_screen_sz(brk);
	struct neural_net *net = init_neural_net(screen_sz, 2, 3, 32);
	set_relu(net);
	struct qlearning *qlrn = init_qlearning(net, screen_sz, num_experiences);


	int ep_cnt = 0, frame_cnt = 0, stat_score = 0, learn = 1;
	int ep_frame_cnt = 0;

//	brk->human_input = 1;
	while (learn) {
		int action, direction;
		double exploration_rate_threshold = drand();
		curr = next;
		next = get_next_experience(qlrn);
		if (curr) {
			breakout_get_screen(brk, &curr->state1, screen_sz);
			curr->screen0 = 1;
		}
		if (next) {
			breakout_get_screen(brk, &next->state0, screen_sz);
			next->reward = 1;
		}


		if (exploration_rate_threshold > exploration_rate) {
			double *screen = qlearning_get_net_inputs(qlrn);
			breakout_get_screen(brk, &screen, screen_sz);
			action = qlearning_max_action(qlrn, qlrn->net); 
		} else {
			action = random() % 2;
		}

		next->action = action;
		direction = (!action) ? 1 : -1;
		change_paddle_pos(brk, direction, 0);
		int ret = breakout_run(brk);

		if (frame_cnt && !(frame_cnt % num_experiences)) {
//			printf("Processing batch of experiences\n");
			for (int i = 0; i < batch_size; i++) {
				double *target_outputs;
				struct experience *tmp = get_rand_experience(qlrn);
				if (!tmp)
					continue;

				calc_activation(qlrn->net, tmp->state0, qlrn->nr_inputs);
				if (tmp->reward)
					calc_activation(qlrn->target_net, tmp->state1, qlrn->nr_inputs);
				target_outputs = get_outputs(qlrn->target_net);
				for (int j = 0; j < qlrn->nr_inputs; j++) {
					if (tmp->reward)
						target_outputs[j] = tmp->reward + gamma * target_outputs[j];
					else
						target_outputs[j] = 0.0f;
				}
				zero_deltas(qlrn->net);
				calc_deltas(qlrn->net, target_outputs);
				apply_deltas(qlrn->net, learning_rate);
				tmp->empty = 1;
				tmp->screen0 = 0;
				tmp->reward = 0;
			}
		}

		if (frame_cnt && !(frame_cnt % target_net_delay)) {
//			printf("Updating target network\n");
			qlearning_duplicate_net(qlrn);
		}

		if (!ret || ep_frame_cnt > max_steps_per_episode) {
			ep_frame_cnt = 0;
			curr->empty = 1;
			next->empty = 1;
			int score = breakout_get_score(brk);
//			printf("GAME OVER! Score: %d\n", score);
 			breakout_reset(brk);

			exploration_rate = min_exploration_rate +
				(max_exploration_rate - min_exploration_rate) *
				exp(-1.0f * exploration_decay_rate * ep_cnt);
			ep_cnt ++;
			stat_score += score;

			if (!(ep_cnt % 1000)) {
				printf("After %d episodes"
					" score/1k episodes: %f eps:%f\n",
						ep_cnt,
						(double)stat_score / 1000.0f,
						exploration_rate);
				stat_score = 0;
			}
		}

		if (ret < 0)
			learn = 0;
		frame_cnt ++;
		ep_frame_cnt ++;
	}

	dump_neural_net(net);
	deinit_qlearning(qlrn);
	deinit_neural_net(net);
	deinit_breakout(brk);
}

int main(int argc, char **argv) {
//	breakout();
//	logic_gate_test(0);
//	logic_gate_test(1);
	deep_q_learn();
	return 0;
}
