# PlantWild notebook: verified facts and issues (read in full: 226 cells, 96 code cells + outputs)

## Verified setup (from code + outputs)
- Data: 18,542 images, 89 classes, official 70/10/20 split; images centre-cropped (ImageOps.fit) to 256x256, held in memory.
- Duplicates: 9x8 difference-hash fingerprint, exact matches only; test copy kept, 513 removed (472 train, 21 val, 20 test) -> 12,573 / 1,799 / 3,657.
- Class imbalance 13.5x (582 vs 43); train 406 vs 31. Class weights ("balanced") + label smoothing 0.1.
- Training: AdamW (wd 0.05), cosine LR, head LR x10, epoch 1 head only, AMP, grad-clip 1.0, batch 32, dropout 0.3.
- Augmentation (train only): RandomResizedCrop(0.4-1), flips, rotation 30, TrivialAugmentWide, RandomErasing 0.25. Test: CenterCrop 224.
- Part 1 best epoch = lowest val LOSS; Parts 4-9 best epoch = highest val macro-F1. Model choice on val F1.

## Headline numbers (all match the outputs)
- Part 1 (10 ep): ConvNeXt-T 70.5% / F1 .675; ResNet50 68.4; EffNet-B0 66.7; MobileNetV3-L 66.5; DenseNet121 66.0; ResNet18 60.6; VGG16 54.8; AlexNet 42.9; ResNet18-scratch 9.9.
- Real gap (clean train - val): ConvNeXt-T 16.3 pts (clean train 84.6, val 68.3). Aug effect 4.9 pts, dropout 1.2 pts.
- Part 2: frozen ConvNeXt-T 59.8% (gap 12.5); fine-tuned 30 ep 72.1% (gap 24.7); CustomCNN (0.4M params) 23.5%; Optuna: no meaningful gain.
- Part 4 (1 seed): MixUp/CutMix gap 11.7 but val F1 -0.029; light aug gap up; class weights/sampler within noise; layer-wise LR val F1 +0.020.
- Part 5 (3 seeds, 10 ep): ConvNeXt-T E0 70.1+-0.1, gap 16.2+-0.4; E5 71.0+-0.5, gap 18.1+-1.6; MobileNetV3-L 66.3+-0.4 (best phone model).
- Part 6: stochastic depth 0.3 gap 16.1 -> 12.4, val F1 0.648 -> 0.646.
- Part 7 (30 ep): aug vs none: ConvNeXt-T gap 30.5 -> 21.2 at ep 10; best-epoch test 70.2 -> 72.7.
- Part 8/9 (final): ConvNeXt-T, 30 ep, SD 0.5, 3 seeds at best val-F1 epoch: test acc 72.7 +-0.2 (72.9/72.7/72.5), macro F1 0.697+-0.001, gap 16.8. At epoch 30: 72.8+-0.3, gap 17.1+-0.3.
- Efficiency (Part 3): ConvNeXt-T 112 MB, 65.5 ms CPU/photo; MobileNetV3-L 17.5 MB, 19.1 ms CPU (Part 3) / 27 ms (Part 5).
- Reliability: ConvNeXt-T 95% CI 69.0-72.0 (10-ep run); McNemar p<=0.001 vs every other model.

## Issues to handle honestly in the report
1. Stochastic depth's ACCURACY gain is not demonstrated. At the best-val-F1 epoch: SD 0.1 = 72.7% (1 seed), SD 0.5 = 72.9/72.7/72.5. The "+0.9" in the notebook compares epoch-30 numbers (72.2 vs 73.1). The GAP reduction (25.0 -> 16.8) is real. Baseline (SD 0.1) has one seed only.
2. Part 10 table mixes epoch-30 values (rows 'no aug', '30 epochs aug') with best-epoch values (final row). Use one convention.
3. Background-masking test (Part 3.7) is area-confounded: 'border hidden' removes 75% of pixels (acc 54.4), 'centre hidden' removes 25% (acc 66.0). Hiding the border hurts MORE, the opposite of the 'model uses the plant' expectation; the notebook's summary sentence is hard to support. Treat as inconclusive.
4. The saved/packaged model (Part 5 final_model/) is ConvNeXt-T E5 at 10 epochs (71.3% test, seed 42), NOT the headline 30-epoch SD-0.5 model. Part 9 does not package its weights.
5. Test set was seen in early runs while choosing epochs (stated in notebook). Later parts choose on validation, but the 70.5%/72.7% may be slightly optimistic.
6. Seed std is unusually small for val acc / gap (72.7 +- 0.0, 16.8 +- 0.0); the 42-seed result comes from a different notebook (F) than seeds 7/2024 (Part 9). Worth a sanity check before quoting '+-0.0'.
7. Near-duplicate check: exact-match dedup only. 85/3657 test images within 6 bits of a train image (Part 1); 47 within 3 bits (Part 3). Accuracy without them changes <0.4 pts.
8. 'PlantVillage = 100%' is a hard-coded dict (4 models, 4 apple classes), taken from the earlier apple notebook, not computed here.
9. Literature comparison: Wei et al. (2024) numbers VERIFIED on arXiv 2408.03120: T-CNN 63.61, DHBP 65.92, MVPDR RN101 67.20, ViT-B/16 70.76, ViT-L/14 76.18.
   'Antoshchuk et al. 2026, ConvNeXt-Tiny 72.2%': closest match found = CEUR-WS Vol-4300 paper07 (2026) ConvNeXt-T fine-tuned on PlantWild, 72.17% on the VALIDATION set (pretrained on PlantVillage). Author not confirmed, and it is validation, not test. Verify before citing.
   Claim 'above all published image-only results' is too strong: 2026 papers report image-only frozen DINOv2-L features at 77.6% on PlantWild (MDPI Applied Sciences 16(20):10427), and one study reproduces MVPDR at 72.27%. Another (arXiv 2504.20948) reports ConvNeXt-Tiny 65.52% on PlantWild. Safe wording: 'competitive with published CNN results; protocols differ'.
10. Integration gap: rag/src/classifier.py loads a 4-class PlantVillage-apple checkpoint format (single Linear head, plain resize); the PlantWild model has 89 classes, Dropout+Linear head and ImageOps.fit preprocessing, and the RAG label map uses 'Apple___Apple_scab' names (PlantWild apple classes: apple black rot, apple leaf, apple mosaic virus, apple rust, apple scab). The PlantWild model is not wired into the advisor yet.
