#ifndef BRANDES_H
#define BRANDES_H
#include "graph.h"
/* Exact betweenness (Brandes 2001), normalised by n(n-1) over ordered pairs,
 * i.e. the quantity KADABRA estimates. Parallel over sources with OpenMP. */
void brandes(const graph_t *g, double *bc);
#endif
