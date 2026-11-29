#!/bin/bash
# usage: ./run.sh <program> [args...]   (one MPI process per line in hosts)
HOSTS=/opt/kadabra/hosts
NP=$(grep -c . "$HOSTS")
mpirun --hostfile "$HOSTS" -np "$NP" --map-by ppr:1:node \
  --prtemca plm_ssh_no_tree_spawn 1 \
  --mca btl tcp,self \
  --mca btl_tcp_if_exclude 127.0.0.0/8,192.168.5.0/24,172.17.0.0/16,172.18.0.0/16 \
  --mca btl_tcp_disable_family 6 \
  "$@"
