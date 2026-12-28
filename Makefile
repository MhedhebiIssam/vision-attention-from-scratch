


download-data:
	@if [ ! -d data/tiny-imagenet-200 ]; then \
		mkdir -p data; \
		wget -c -P data/ http://cs231n.stanford.edu/tiny-imagenet-200.zip; \
		unzip -o data/tiny-imagenet-200.zip -d data/; \
	else \
		echo "Tiny ImageNet dataset already exists."; \
	fi