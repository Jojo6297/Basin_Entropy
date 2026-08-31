#!/bin/bash

for num in $(seq 0 99)
do
	## Run these sequentially, not simultaneously

	## Network generation
	## 0 - 499
	#seed=$((42+num*107))
	#nohup python -u /home/jyoti/3Entropy_new/scripts/0_network_generation.py ${num} ${seed} > nohup.out &

	## Attractor generation
	## 0 - 499
	#nohup python -u /home/jyoti/3Entropy_new/scripts/1_attractor_generation.py ${num} > nohup.out &

	## Entropy calculation
	## 0 - 6
	#nohup python -u /home/jyoti/3Entropy_new/scripts/2_entropy_calculation.py ${num} > nohup.out &

	## Diversity calculation
	## 0 - 6
	#nohup python -u /home/jyoti/3Entropy_new/scripts/4_diversity_calculation.py ${num} > nohup_${num}.out &
done
