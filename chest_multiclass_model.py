import imgaug.augmenters as iaa
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications import VGG16
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import Sequence

# Define paths for the cancerous types
cancerous_train_dir = '/chest_cancer copy/train/Cancerous'
cancerous_valid_dir = '/chest_cancer copy/valid/Cancerous'
cancerous_test_dir = '/chest_cancer copy/test/Cancerous'
weights_dir = '/vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5'

# Custom ImageDataGenerator using imgaug for advanced augmentations
class CustomImageDataGenerator(Sequence):
    def __init__(self, image_data_generator, directory, batch_size, target_size, class_mode, augmenters):
        self.image_data_generator = image_data_generator
        self.directory = directory
        self.batch_size = batch_size
        self.target_size = target_size
        self.class_mode = class_mode
        self.augmenters = augmenters
        self.flow = self.image_data_generator.flow_from_directory(
            self.directory,
            target_size=self.target_size,
            batch_size=self.batch_size,
            class_mode=self.class_mode
        )

    def __len__(self):
        return len(self.flow)

    def __getitem__(self, idx):
        images, labels = self.flow[idx]
        images = self.augmenters(images=images)
        images = np.concatenate(images, axis=0)  # Stack augmented images
        images = images.reshape(-1, 224, 224, 3)  # Reshape to include color channel
        return images, labels


# Modify augmentation sequence to be less aggressive
seq = iaa.Sequential([
    iaa.ContrastNormalization((0.95, 1.05)),
    iaa.Multiply((0.98, 1.02)),
    iaa.Affine(rotate=(-10, 10)),
    iaa.Fliplr(0.5),
    iaa.ShearX((-5, 5)),
    iaa.ShearY((-5, 5)),
    iaa.Crop(percent=(0, 0.02)),
])

# Data generators
train_datagen = ImageDataGenerator(rescale=1./255)
valid_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = CustomImageDataGenerator(
    train_datagen,
    cancerous_train_dir,
    batch_size=32,
    target_size=(224, 224),
    class_mode='categorical',
    augmenters=seq
)

validation_generator = valid_datagen.flow_from_directory(
    cancerous_valid_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

test_generator = test_datagen.flow_from_directory(
    cancerous_test_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

# Calculate class weights
class_weights = compute_class_weight('balanced', classes=np.unique(train_generator.flow.classes), y=train_generator.flow.classes)
class_weights = dict(enumerate(class_weights))

# Load the VGG16 model with pre-trained weights, excluding the top (fully connected) layers
base_model = VGG16(weights=weights_dir, include_top=False, input_shape=(224, 224, 3))

# Freeze the base model
base_model.trainable = False

# Adding custom top layers
x = base_model.output
x = Flatten()(x)
x = Dense(512, activation = 'relu')(x)
x = Dropout(0.5)(x)
x = Dense(3, activation='softmax')(x)

model = Model(inputs = base_model.input, outputs = x)

# Compile the model
model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])

# Callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6)

# Train the model
history = model.fit(
    train_generator,
    epochs=50,
    validation_data=validation_generator,
    class_weight=class_weights,
    callbacks=[early_stopping, reduce_lr]
)

# Evaluate the model
test_loss, test_acc = model.evaluate(test_generator)
print(f'Test accuracy: {test_acc}')

# Save the model
model.save('multiclass_classification_model_v5.keras')
