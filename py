# ===============================
# 1. Convert categorical data
# ===============================

# One-hot encode categorical columns
dataset = pd.get_dummies(dataset, columns=["sex", "smoker", "region"], drop_first=True)

# ===============================
# 2. Split dataset (80% train, 20% test)
# ===============================

train_dataset = dataset.sample(frac=0.8, random_state=0)
test_dataset = dataset.drop(train_dataset.index)

# ===============================
# 3. Separate labels
# ===============================

train_labels = train_dataset.pop("expenses")
test_labels = test_dataset.pop("expenses")

# ===============================
# 4. Normalize data
# ===============================

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
train_dataset = scaler.fit_transform(train_dataset)
test_dataset = scaler.transform(test_dataset)

# ===============================
# 5. Build Model
# ===============================

import tensorflow as tf
from tensorflow.keras import layers

model = tf.keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=[train_dataset.shape[1]]),
    layers.Dense(64, activation='relu'),
    layers.Dense(1)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
    loss='mae',
    metrics=['mae']
)

# ===============================
# 6. Train Model
# ===============================

history = model.fit(
    train_dataset,
    train_labels,
    epochs=100,
    validation_split=0.2,
    verbose=0
)

# ===============================
# 7. Evaluate Model
# ===============================

loss, mae = model.evaluate(test_dataset, test_labels, verbose=2)
print("Mean Absolute Error:", mae)
