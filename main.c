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
	deinit_breakout(brk);
}

static void build_state(double *dst, struct breakout *brk) {
	double paddle_cx = brk->blck->pos_x + brk->blck->width * 0.5;
	dst[0] = paddle_cx / 48.0;
	dst[1] = brk->ball_pos_x / 48.0;
	dst[2] = brk->ball_pos_y / 64.0;
	dst[3] = (double)brk->ball_vel_x;
	dst[4] = (double)brk->ball_vel_y;
	dst[5] = (brk->ball_pos_x - paddle_cx) / 48.0;
}

void deep_q_learn(void) {
	int max_steps_per_episode = 30000;
	int num_experiences = 100000;
	int batch_size = 32;
	int train_freq = 16;
	double learning_rate = 0.001;
	double gamma = 0.95;
	double tau = 0.005;
	double eps_rate = 1.0;
	double min_eps_rate = 0.001;
	double max_eps_rate = 1.0;
	double eps_decay_rate = 0.006;

	struct breakout *brk = init_breakout();
	int state_sz = 6, nr_actions = 3;
	struct neural_net *net = init_neural_net(state_sz, nr_actions, 2, 64);
	set_relu(net);
	net->linear_output = 1;
	struct qlearning *qlrn = init_qlearning(net, state_sz, num_experiences);

	int learn = 1, ep_cnt = 0, frame_cnt = 0, ep_frame_cnt = 0;
	int stat_score = 0, max_score = 0, timeouts = 0, nr_batches = 0;

	while (learn) {
		struct experience *e = get_next_experience(qlrn);
		build_state(e->state0, brk);

		int action;
		if (drand() > eps_rate) {
			calc_activation(qlrn->net, e->state0, state_sz);
			action = qlearning_max_action(qlrn, qlrn->net);
		} else {
			action = random() % nr_actions;
		}

		change_paddle_pos(brk, action - 1, 0);
		int ret = breakout_run(brk);
		int score = breakout_get_score(brk);
		int done = (!ret || ep_frame_cnt >= max_steps_per_episode);

		build_state(e->state1, brk);

		e->action = action;
		double shaping = fabs(e->state0[5]) - gamma * fabs(e->state1[5]);
		e->reward = (brk->paddle_hit ? 1.0 : 0.0) +
			((!ret && score < brk->nr_blocks) ? -1.0 : 0.0) +
			2.0 * shaping;
		e->done = done;
		e->empty = 0;

		if (qlrn->exp_filled >= batch_size && !(frame_cnt % train_freq)) {
			struct neural_net *target_net = qlrn->target_net;
			nr_batches++;
			for (int i = 0; i < batch_size; i++) {
				struct experience *tmp = get_rand_experience(qlrn);
				if (!tmp)
					continue;

				double max_q = 0.0;
				if (!tmp->done) {
					calc_activation(net, tmp->state1, state_sz);
					int best_a = qlearning_max_action(qlrn, net);
					calc_activation(target_net, tmp->state1, state_sz);
					max_q = get_outputs(target_net)[best_a];
				}

				calc_activation(net, tmp->state0, state_sz);
				double *outputs = get_outputs(net);
				double target[3] = { outputs[0], outputs[1], outputs[2] };

				double td = (tmp->reward + gamma * max_q) - outputs[tmp->action];
				if (td > 10.0) td = 10.0;
				else if (td < -10.0) td = -10.0;
				target[tmp->action] = outputs[tmp->action] + td;

				zero_deltas(net);
				calc_deltas(net, target);
				accum_deltas(net);
			}
			adam_step(net, batch_size, learning_rate * (0.2 + 0.8 * eps_rate));
			soft_copy_neural_net(net, target_net, tau);
		}

		if (done) {
			if (ret && ep_frame_cnt >= max_steps_per_episode)
				timeouts++;
			if (score > max_score)
				max_score = score;
			ep_frame_cnt = 0;
			breakout_reset(brk);

			eps_rate = min_eps_rate +
				(max_eps_rate - min_eps_rate) *
				exp(-eps_decay_rate * ep_cnt);
			ep_cnt++;
			stat_score += score;

			if (!(ep_cnt % 100)) {
				printf("After %d episodes 100 ep avg: %.2f max: %d timeouts: %d eps: %.3f batches: %d\n",
					ep_cnt, (double)stat_score / 100.0, max_score, timeouts,
					eps_rate, nr_batches);
				fflush(stdout);
				nr_batches = 0;
				stat_score = 0;
				max_score = 0;
				timeouts = 0;
			}
		}

		if (ret < 0)
			learn = 0;
		frame_cnt++;
		ep_frame_cnt++;
	}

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
