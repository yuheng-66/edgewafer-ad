.PHONY: train test demo

train:
	python3 scripts/run_colab_benchmark.py

test:
	python3 -m unittest discover -s tests -v

demo:
	open docs/index.html
