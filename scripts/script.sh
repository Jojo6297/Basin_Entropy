#!/bin/bash

for num in $(seq 0 3)
do
	## Run these sequentially, not simultaneously

	## Network generation
	## 0 - 499
	#seed=$((42+num*107))
	#nohup python -u /home/jyoti/4Entropy/scripts/0_network_generation.py ${num} ${seed} > nohup.out &

	## Attractor generation
	## 0 - 499
	#nohup python -u /home/jyoti/4Entropy/scripts/1_attractor_generation.py ${num} > nohup.out &

	## Entropy calculation
	## 0 - 3, true/false
	#nohup python -u /home/jyoti/4Entropy/scripts/2_entropy_calculation.py ${num} > nohup.out &

	## Diversity calculation
	## 0 - 3
	#nohup python -u /home/jyoti/4Entropy/scripts/3_diversity_calculation.py ${num} > nohup.out &

	## Plotting entropy - attractor relation
	## 0 - 3, true/false
	#nohup python -u /home/jyoti/4Entropy/scripts/4_entropy_attractor_relations.py ${num} > nohup.out &
done
