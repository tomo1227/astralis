.PHONY: run
run:
	cargo run -p ui

.PHONY: up
up:
	docker compose up -d

.PHONY: down
down:
	docker compose down

.PHONY: prune
prune:
	docker system prune -a

.PHONY: delete
delete:
	docker compose down --rmi all --volumes --remove-orphans

.PHONY: log
log:
	docker compose logs -f

.PHONY: sd_test
sd_test:
	cargo run -p star-detection -- testdata/stack/img1.jpg tmp/aaa.jpg --max-dimension 1536 --output-json tmp/stars.json

.PHONY: sd_test_fast
sd_test_fast:
	cargo run --release -p star-detection -- testdata/stack/img1.jpg tmp/aaa.jpg --max-dimension 1536 --output-json tmp/stars.json

.PHONY: dg_test
dg_test:
	cargo run -p detection-ground -- testdata/stack/img1.jpg tmp/ground-mask.png --analysis-max-dimension 2000

.PHONY: dg_test_fast
dg_test_fast:
	cargo run --release -p detection-ground -- testdata/stack/img1.jpg tmp/ground-mask.png --analysis-max-dimension 1500

.PHONY: ss_test
ss_test:
	cargo run -p star-stack -- testdata/stack tmp/stacked-testdata.jpg --reference-image testdata/stack/img1.jpg --reference-stars tmp/stars.json --ground-mask tmp/ground-mask.png --max-images 5 --stack-mode sigma-clip

.PHONY: ss_test_fast
ss_test_fast:
	cargo run --release -p star-stack -- testdata/stack tmp/stacked-testdata.jpg --reference-image testdata/stack/img1.jpg --reference-stars tmp/stars.json --ground-mask tmp/ground-mask.png --max-images 5 --stack-mode sigma-clip
