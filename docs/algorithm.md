# Algorithm details

## 1. Dataset split

The 1,000 WAV recordings are mapped to five labels: AS, MR, MS, MVP, and N. A stratified 80/20 split creates 160 training and 40 test recordings per class. Test files are not used to construct the filter bands.

## 2. Cleaning and onset detection

Each WAV is converted to mono and amplitude-normalized. A short moving average of the signal is subtracted to reduce slow baseline drift. The absolute-value envelope is smoothed over approximately 25 ms. A conservative adaptive threshold is estimated from the beginning noise level, the lower envelope percentile, and a small fraction of the maximum envelope.

The onset is the first short run of samples above that threshold. Samples before the onset and inactive tail samples are removed. This makes the time origin correspond to the first sustained heart sound instead of the beginning of the file.

## 3. Rhythm and measurement

Peaks in the smoothed energy envelope are detected with a minimum separation of 250 ms. The median valid peak spacing is the estimated beat period. BPM is calculated as `60 / period`. The target duration is three estimated periods. The notebook also records the dominant FFT frequency and the 95th-percentile absolute amplitude.

## 4. Temporal normalization

The segment starts at the detected onset and spans approximately three beats. Short segments are edge-padded; every segment is resampled to 512 points. Therefore every recording has the same comparison axis while its original duration and sampling rate remain in the preprocessing report.

## 5. Central filters and bounds

For each class, all normalized training signals are overlaid. The filter stores the pointwise mean, minimum, maximum, and robust 5th/95th percentile bands. The mean is the central filter. The min/max band shows the complete training range; the robust band makes the effect of outliers visible without replacing the requested extrema.

## 6. Interval baseline

A test signal receives one score per class based on how close it is to the central filter and how much of it lies within the class interval. This is a transparent baseline, but it cannot learn unequal importance across scales or features.

## 7. Adam optimization

The learned classifier receives 64 downsampled shape values, the five interval scores, BPM, three-beat duration, dominant frequency, and amplitude. A small tanh hidden layer and softmax output are optimized with Adam. Adam updates first and second moment estimates of the gradients, allowing the model to increase or reduce the influence of overlapping filter regions and the auxiliary measurements.

The notebook reports training loss, training accuracy, test accuracy, and a confusion matrix. In the executed experiment, interval scoring reached 41.0% test accuracy and Adam reached 78.5% on the same 200 held-out recordings.

## 8. Interpretation

The result is a research experiment, not a medical diagnostic system. The training/test gap indicates some overfitting. A future study should use patient-level splits when patient identifiers are available, repeated stratified cross-validation, and comparison with MFCC+DWT plus SVM or a carefully regularized neural model.
