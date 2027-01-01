import torch
import torch.nn
import torch.optim as optim
import os
import json

from tqdm import tqdm
from extract.extract import fetch_transform
from nnet.model import BasicNN
from torch.utils.data import DataLoader, random_split
from nnet.data_gen import CoverTypeDataset
from plots.plot_utils import plot_accuracy_loss, plot_confusion_matrix

# Load params.json file
with open("params.json", "r", encoding="utf-8") as f:
    params = json.load(f)

model_name = params['model_name']
data_file = params['data_path']

BATCH_SIZE = params['model_params']['batch_size']
NUM_EPOCHS = params['model_params']['num_epochs']
only_train = params['only_train']
lr = params['model_params']['learning_rate']
train_prop = params['model_params']['train_size']
val_prop = params['model_params']['val_size']

train_losses, val_losses = [], []
train_accs, val_accs= [], []
y_preds, y_test = [], []
epochs = []

if __name__ == "__main__":
   
    data_path =  f'{os.getcwd()}/data'
    X, y = fetch_transform(data_path=data_path)

    model = BasicNN(input_dim = X.shape[1], num_classes=7)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()

    full_data = CoverTypeDataset(file_path=data_file)
    train_size = int(len(full_data) * train_prop)
    val_size = int(len(full_data) * val_prop)
    test_size = len(full_data) - (train_size + val_size)

    train_data, val_data, test_data = random_split(full_data, [train_size, val_size, test_size])

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=True)

    # Training loop
    for epoch in tqdm(range(NUM_EPOCHS), desc = "### Training ### ", leave = False):
        epochs.append(epoch)
        tqdm.write(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        model.train()
        running_loss = 0.0
        total_correct = 0

        for features, labels in tqdm(train_loader):
            optimizer.zero_grad()

            outputs = model(features)
            preds_values, preds_class = torch.max(outputs, 1)
            loss = criterion(outputs, labels) 

            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * features.size(0)
            total_correct += (preds_class == labels).sum().item()
            
        train_loss = running_loss / len(train_loader.dataset)
        train_losses.append(train_loss)

        train_acc = total_correct / len(train_loader.dataset)
        train_accs.append(train_acc)

        # Validation phase
        model.eval()
        running_loss = 0.0
        total_correct = 0
        with torch.no_grad():
            for features, labels in tqdm(val_loader, desc =  "### Validation ###"):
                outputs = model(features)
                preds_values, preds_class = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                running_loss += loss.item() * features.size(0)
                total_correct += (preds_class == labels).sum().item()

        val_loss = running_loss / len(val_loader.dataset)
        val_losses.append(val_loss)

        val_acc = total_correct / len(val_loader.dataset)
        val_accs.append(val_acc)

        print(f"Epoch: {(epoch+1)} / {NUM_EPOCHS}. Train acc: {train_acc}. Val acc: {val_acc}. Train loss: {train_loss}. Val loss: {val_loss}. LR: {optimizer.param_groups[0]['lr']} \n")


    # Create subfolder for that particular model
    os.makedirs(f"{os.getcwd()}/saved_models/{model_name}", exist_ok=True)
    os.makedirs(f"{os.getcwd()}/plots/{model_name}", exist_ok=True)
    torch.save(model, f'{os.getcwd()}/saved_models/{model_name}/{model_name}.pt')


    plot_accuracy_loss(epochs=NUM_EPOCHS, training_loss=train_losses,val_loss=val_losses,
                       training_acc=train_accs, val_acc=val_accs, output_path=f'{os.getcwd()}/plots/{model_name}/acc_loss.png')
    
    # Save parameters to model output folder
    with open(f'{os.getcwd()}/saved_models/{model_name}/params.json', 'w', encoding='utf-8') as f:
        json.dump(params, f, indent=4, ensure_ascii=False)

    # Evaluate model on test set
    if only_train is False:
        model_path = f'{os.getcwd()}/saved_models/{model_name}/{model_name}.pt'
        model = torch.load(model_path, map_location="cpu", weights_only=False)
        model.eval()

        total_correct = 0
        with torch.no_grad():
            for features, labels in tqdm(test_loader, desc =  "### Testing ###"):
                outputs = model(features)
                preds_values, preds_class = torch.max(outputs, 1)
                total_correct += (preds_class == labels).sum().item()

                y_preds.extend(preds_class.tolist())
                y_test.extend(labels.tolist())

        print(f"Testing Accuracy: {total_correct / len(test_loader.dataset)}")
        plot_confusion_matrix(y_pred = y_preds, 
                              y_test = y_test, 
                              output_path=f'{os.getcwd()}/plots/{model_name}/CM.png')