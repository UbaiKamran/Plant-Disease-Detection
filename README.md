# Plant disease detection from leaf images

Tells whether a tomato or potato leaf is healthy or which of 11 disease classes it has, from one photo.
It uses classical machine learning only (SVM, Random Forest and KNN on colour and texture features).</br>
### Live Site Link : https://plant-disease-detection-hazel.vercel.app/
## Run the app

Double-click `run_app.bat`. The page opens at http://127.0.0.1:8000. Close the window to stop it.

## Results

Trained on 14,530 PlantVillage leaves and tested on 3,633 that were not used for training or tuning.

| Model | Accuracy | Macro F1 | Macro F1 with SMOTE | Colour only (F1) | Texture only (F1) | Tomato only (F1) |
|---|---|---|---|---|---|---|
| **SVM** | **98.46%** | **0.981** | 0.981 | 0.975 | 0.966 | 0.986 |
| Random Forest | 96.97% | 0.963 | 0.973 | 0.968 | 0.883 | 0.964 |
| KNN | 96.34% | 0.957 | 0.956 | 0.966 | 0.890 | 0.966 |

- The app uses the SVM with calibrated confidence: 98.49% accuracy, 0.981 macro F1 (3,578 of 3,633 correct).
- For the simpler question, diseased or healthy, the app is right on 3,628 of 3,633 leaves (99.86%). It missed 2 of 3,285 diseased leaves.
- Version 1 of this project scored 96.78% and 0.963 on the same test leaves.
- SMOTE helped Random Forest, and made almost no difference to the SVM and KNN.
- Adding texture to colour helped only the SVM.
- Six test photos have a near-copy in the training set. Removing them does not change the scores.

## Limits

The scores apply to photos like the PlantVillage ones: one leaf on grey paper in similar light. In simulated tests,
white paper led to "Not sure", and changes in lighting or sharpness made it call some healthy leaves diseased. On 85 field photos from the PlantDoc
dataset, only 5 answers were right (5.9%). The app says "Not sure" when a photo looks unlike the training
leaves, and did so on 84 of those 85. Adding 883 field photos to the training data raised field accuracy
to 35.3%, which is still too low to rely on.

## Folders

| Folder | What is in it |
|---|---|
| `app/` | The web app: `server.py`, the page in `static/`, and the trained model |
| `test_photos/` | 130 photos to upload yourself, 10 per condition, none used in training |
| `training/` | The code that builds and tests the models |
| `data/` | The PlantVillage images, the train/test split and the extracted features |
| `results/` | Scores, tuning results and the confusion matrix |
| `docs/` | The project document |
| `archive/version_1/` | The first version of the app, model and charts |

## Data

Two files are too large for GitHub, so a fresh clone does not have them: `data/tomato_potato.zip` (the PlantVillage
images) and `data/features.npz` (made by `training/extract.py`). The app does not need either one.

## Train again

Install the extra packages first: `.venv\Scripts\python.exe -m pip install -r training/requirements.txt`

Run these from this folder, in order, with `.venv\Scripts\python.exe`:

1. `training/extract.py` measures 1,198 colour and texture values per image (about 8 minutes).
2. `training/tune.py svm`, then `rf` and `knn`, picks settings by 3-fold cross-validation on the training images.
3. `training/evaluate.py svm`, then `rf` and `knn`, scores each model on the test images.
4. `training/export.py` builds the model the app uses, and its charts. It needs `results/field_test.json`.

`training/field_test.py <PlantDoc clone>` repeats the field photo test. `training/make_samples.py` picks the app's sample leaves,
and `training/make_test_photos.py` fills `test_photos/`.
