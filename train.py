from preprocess import images, ages 
from model import model

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    images,
    ages,
    test_size= 0.2,
    random_state= 42
)

history = model.fit(
    X_train,
    y_train,
    validation_data = (X_test, y_test),
    epochs = 10,
    batch_size = 32
)

model.save("age_model.h5")