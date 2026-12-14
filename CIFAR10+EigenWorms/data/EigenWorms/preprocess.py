import numpy as np
from sktime.datasets import load_from_tsfile_to_dataframe
from sklearn.model_selection import train_test_split
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

train_x, train_y = load_from_tsfile_to_dataframe(os.path.join(ROOT_DIR, 'EigenWorms_TRAIN.ts'))
test_x, test_y = load_from_tsfile_to_dataframe(os.path.join(ROOT_DIR, 'EigenWorms_TEST.ts'))
train_x_np = np.array(train_x.to_numpy().tolist())
test_x_np = np.array(test_x.to_numpy().tolist())
x_np = np.concatenate([train_x_np, test_x_np], axis=0)
y_np = np.concatenate([train_y, test_y], axis=0).astype(int)
# to let the label start from 0
y_np = y_np - 1
print('In total: ', x_np.shape, y_np.shape)

X_train, X_test, y_train, y_test = train_test_split(x_np, y_np, test_size=0.3, shuffle=True, stratify=y_np)
X_val, X_test, y_val, y_test = train_test_split(X_test, y_test, test_size=0.5, shuffle=True, stratify=y_test)
print('Train/Val/Test split: ', X_train.shape, X_val.shape, X_test.shape)

np.save(os.path.join(ROOT_DIR, 'trainx.npy'), X_train)
np.save(os.path.join(ROOT_DIR, 'trainy.npy'), y_train)
np.save(os.path.join(ROOT_DIR, 'validx.npy'), X_val)
np.save(os.path.join(ROOT_DIR, 'validy.npy'), y_val)
np.save(os.path.join(ROOT_DIR, 'testx.npy'), X_test)
np.save(os.path.join(ROOT_DIR, 'testy.npy'), y_test)


