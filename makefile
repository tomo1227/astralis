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
	cargo run -p star-detection -- testdata/aaa.jpg tmp/aaa.jpg --max-dimension 36

.PHONY: ss_test
ss_test:
	cargo run -p star-stack -- testdata tmp/stacked-testdata.jpg --max-dimension 1536 --max-images 5 --stack-mode sigma-clip --reference-mode median

.PHONY: dg_test
dg_test:
	cargo run -p detection-ground -- testdata/aaa.jpg tmp/ground-mask-aaa.png --analysis-max-dimension 2000

.PHONY: ground_mask_test
ground_mask_test:
	cargo run -p detection-ground -- testdata/DSC01521.jpg tmp/sky-mask-only.png

.PHONY: ground_mask_multi_test
ground_mask_multi_test:
	cargo run -p detection-ground -- testdata/DSC01521.jpg tmp/sky-mask-multi.png --extra-input testdata/DSC01522.jpg --extra-input testdata/DSC01523.jpg --extra-input testdata/DSC01524.jpg --analysis-max-dimension 1280

.PHONY: ss_composite_test
ss_composite_test:
	cargo run -p star-stack -- testdata tmp/stacked-composite.jpg --max-dimension 1536 --max-images 5 --stack-mode sigma-clip --ground-stack-mode mean --reference-mode median --save-ground-mask tmp/ground-mask.png
