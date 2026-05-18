from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load the dataset
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=10000)

# Pad the sequences to the same length
X_train = pad_sequences(X_train, maxlen=100)
X_test = pad_sequences(X_test, maxlen=100)

from keras.layers import Embedding, Conv1D, MaxPooling1D, GlobalMaxPooling1D

maxlen = 100 # Defining maxlen based on previous pad_sequences usage
bmodel = Sequential([
 Embedding(input_dim=10000, output_dim=32, input_length=maxlen),
 Conv1D(32, 7, activation='relu'), MaxPooling1D(5),
 Conv1D(32, 7, activation='relu'), GlobalMaxPooling1D(),
 Dense(1, activation='sigmoid')
])

bmodel.compile(
 optimizer='rmsprop', loss='binary_crossentropy', metrics=['acc']
)

history = bmodel.fit(
 X_train, y_train, epochs=16, batch_size=128, validation_split=0.2
)

score = bmodel.evaluate(X_test, y_test)
print("Test loss:", score[0])
print("Test accuracy:", score[1])

acc = history.history['acc']
val_acc = history.history['val_acc']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs = range(1, len(acc) + 1)

# Plot the training and validation accuracy & loss
plt.plot(epochs, acc, 'bo', label='Training acc')
plt.plot(epochs, val_acc, 'b', label='Validation acc')
plt.plot(epochs, loss, 'bo', label='Training loss', color='red')
plt.plot(epochs, val_loss, 'b', label='Validation Loss', color='red')
plt.title('Training and validation accuracy')
plt.xlabel('Epochs'), plt.ylabel('Accuracy'), plt.legend(), plt.show()

