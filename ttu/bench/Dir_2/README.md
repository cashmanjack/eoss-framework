# TrueKNN ray direction and exactness runs (F633, F635)
Third party: vani-nag/OWLRayTracing samples/s01-trueknn (Apache 2.0 file; README adds a non commercial notice). Its source is not in this repo.
We ran a port of it to the Arkade OWL tree (frame buffer in device memory, clock probes), kept in /var/tmp/cashman3_tk/tkdir.
Lines build.sh and the runners rely on, added by us:
- deviceCode.cu.in, ray generation: the ray direction is `vec3f(TKDIR == 0, TKDIR == 1, TKDIR == 2)`, or for TKDIR 3 one random unit vector per query (same function as ttu/bench/Dir_1/dir_dev.cu). The port's own direction is +z.
- hostCode.cpp, observer: after the last round, if the environment variable TK_FB is set, the host copy of the neighbor buffer is written to that new file.
