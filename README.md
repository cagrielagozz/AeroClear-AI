# AeroClear AI

Deep Learning-Based Aerial Image Enhancement

A lightweight residual U-Net restores a 256 × 256 RGB view from a cloudy RICE1 image. The Streamlit demo uses the included model locally on a CPU. It does not train a model or send uploaded images to a remote inference service.

## Windows setup

Use 64-bit Python 3.12. Extract the project, open PowerShell in the folder containing app.py and run these commands once with internet access.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Keep the project and environment in the same location. Double-click **Run_Demo.bat** or run the following command from the project folder. The first model load may take a few seconds.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open the local URL printed in the terminal, usually http://127.0.0.1:8501. Keep the terminal open. Press Ctrl+C to stop. No GPU, API key or network connection is required after setup. Rehearse with Wi-Fi disabled before class.

## Live demo

1. Extract RICE1.zip outside the repository. Select cloud/163.png as the input. The model automatically predicts an enhanced version.
2. Select label/163.png as the reference. The demo should report about 27.76 dB PSNR, 0.9082 SSIM and 0.03421 MAE. The changes are relative to the unprocessed input.
3. Compare cloud/19.png and label/19.png to see a smaller gain and a color shift. Use pair 408 from validation to show a case where SSIM improves but MAE rises.
4. Remove the reference to hide the scores. Use matching scenes with identical dimensions. The app cannot verify geographic alignment.

For 512 × 512 inputs, the app averages 2 × 2 blocks as in training. For other sizes it resizes the central square to 256 × 256. It accepts PNG or JPEG files up to 12 MB and 20 million pixels. The output may shift colors or soften detail. It cannot verify missing terrain.

## Training and evaluation

Get [RICE1 from the authors](https://github.com/BUPTLdy/RICE_DATASET). The dataset is excluded from this repository. It contains paired Google Earth views with the cloud layer on and off. The original ZIP must contain cloud/0.png through cloud/499.png and the corresponding label files at the root.

Open notebooks/AeroClear_Training.ipynb in Google Colab and select a GPU runtime. Upload the original RICE1.zip in the Files panel. Use train mode and run all cells. Save the automatically downloaded AeroClear_Validation.zip before closing the session.

For evaluation of a fixed checkpoint, place both the original data and its AeroClear_Validation.zip in the Colab Files panel, change MODE to "test" and run all cells. This uses the saved model without retraining. A fresh run can vary across hardware. The demo verifies the supplied checkpoint by SHA-256. To use your own reviewed checkpoint, replace the model and update SHA256 in app.py to its verified digest.

The project split keeps inferred neighboring tiles together. With seed 42, we used 338 pairs for training, 54 for validation and 108 for testing. Groups 0 and 3 form the test set. Group 7 forms the validation set. The model has 487,331 trainable parameters. Training stopped after 18 epochs. Epoch 12 had the lowest validation MAE (0.05005).

| Test mean over 108 RGB pairs | PSNR (dB) | SSIM | MAE |
|---|---:|---:|---:|
| Input | 17.79 | 0.8153 | 0.11588 |
| Enhanced | 23.26 | 0.8558 | 0.06701 |

Both comparisons use the same clean reference at 256 × 256. Test images come from only two inferred scene groups. These scores do not establish performance on drone imagery or real fog.

## References

- [Lin et al. (2019), A Remote Sensing Image Dataset for Cloud Removal](https://arxiv.org/abs/1901.00600)
- [Ronneberger et al. (2015), U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
