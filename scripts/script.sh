#!/bin/bash

for num in $(seq 0 499)
do
	## Run these sequentially, not simultaneously

	## Network generation
	## run for: num -> 0 - 499
	#seed=$((42+num*107))
	#nohup python -u /home/.../scripts/0_network_generation.py ${num} ${seed} > nohup.out &

	## Attractor generation
	## run for: num -> 0 - 499
	#nohup python -u /home/.../scripts/1_attractor_generation.py ${num} > nohup.out &

	## Entropy calculation
	## run for: num -> 0 - 3
	#nohup python -u /home/.../scripts/2_entropy_calculation.py ${num} > nohup.out &

	## Diversity calculation
	## run for: num -> 0 - 3
	#nohup python -u /home/.../scripts/3_diversity_calculation.py ${num} > nohup.out &

	## Plotting entropy - attractor relation
	## run for: num -> 0 - 3
	#nohup python -u /home/.../scripts/4_entropy_attractor_relations.py ${num} > nohup.out &
done
