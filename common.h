#ifndef __COMMON_H__
#define __COMMON_H__

#include <stdlib.h>
#include <string.h>
#include <time.h>

// added for experiments with memory layout on performance

inline void *alloc(size_t sz) {
	void *ret = malloc(sz);
	memset(ret, 0, sz);
	return ret;
}

inline void release(void *p) {
	free(p);
}

inline void init_rand(void) {
	srandom(time(NULL));
}

inline double drand(void) {
	return (double)random() / (double)RAND_MAX;
}
#endif
