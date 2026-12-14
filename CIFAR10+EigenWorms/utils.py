import torch
import torchvision
import torchvision.transforms as transforms
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
import sys
current_directory = os.path.dirname(os.path.abspath(__file__))

def get_CIFAR10(bs_train,bs_test):
    data_folder = os.path.join(current_directory, 'data')
    if not os.path.exists(data_folder):
        os.makedirs(data_folder)
    train_dataset = torchvision.datasets.CIFAR10(root=data_folder,
                                               train=True,
                                               transform=transforms.ToTensor(),
                                               download=True)

    test_dataset = torchvision.datasets.CIFAR10(root=data_folder,
                                              train=False,
                                              transform=transforms.ToTensor())
    print('Length of original training set: ', len(train_dataset))
    print('Length of original test set: ', len(test_dataset))

    train_dataset, valid_dataset = torch.utils.data.random_split(train_dataset, [47000, 3000])

    # Data loader
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                               batch_size=bs_train,
                                               shuffle=True)

    valid_loader = torch.utils.data.DataLoader(dataset=valid_dataset,
                                              batch_size=bs_test,
                                              shuffle=False)

    test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                              batch_size=bs_test,
                                              shuffle=False)

    return train_loader, valid_loader, test_loader


def noise_padded_transform(x, noise):
    # x.shape = 3 x 32 x 32
    x = x.permute(0, 2, 1)
    # x.shape = channel x width x height
    x = x.reshape(-1, x.size(2))
    # x.shape = 96 x 32
    out = torch.cat((x, noise), dim=-1)
    # out.shape = 96 x 1000
    return out

def get_noisy_CIFAR10(bs_train, bs_test):
    data_folder = os.path.join(current_directory, 'data')
    if not os.path.exists(data_folder):
        os.makedirs(data_folder)

    noise = torch.randn(96, 968, dtype=torch.float32)

    train_dataset = torchvision.datasets.CIFAR10(root=data_folder,
                                               train=True,
                                               transform=transforms.Compose([
                                                   transforms.ToTensor(),
                                                   transforms.Lambda(lambda x: noise_padded_transform(x, noise))
                                               ]),
                                               download=True)

    test_dataset = torchvision.datasets.CIFAR10(root=data_folder,
                                              train=False,
                                              transform=transforms.Compose([
                                                   transforms.ToTensor(),
                                                   transforms.Lambda(lambda x: noise_padded_transform(x, noise))
                                               ]))
    print('Length of original training set: ', len(train_dataset))
    print('Length of original test set: ', len(test_dataset))

    train_dataset, valid_dataset = torch.utils.data.random_split(train_dataset, [47000, 3000])

    # Data loader
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                               batch_size=bs_train,
                                               shuffle=True)

    valid_loader = torch.utils.data.DataLoader(dataset=valid_dataset,
                                              batch_size=bs_test,
                                              shuffle=False)

    test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                              batch_size=bs_test,
                                              shuffle=False)

    return train_loader, valid_loader, test_loader

def get_EigenWorms(batch_size):
    train_data = np.load(os.path.join(current_directory, 'data/EigenWorms/trainx.npy'))
    train_labels = np.load(os.path.join(current_directory, 'data/EigenWorms/trainy.npy'))
    test_data = np.load(os.path.join(current_directory, 'data/EigenWorms/testx.npy'))
    test_labels = np.load(os.path.join(current_directory, 'data/EigenWorms/testy.npy'))
    valid_data = np.load(os.path.join(current_directory, 'data/EigenWorms/validx.npy'))
    valid_labels = np.load(os.path.join(current_directory, 'data/EigenWorms/validy.npy'))

    ## Train data:
    train_dataset = TensorDataset(Tensor(train_data).float(), Tensor(train_labels).long())
    train_loader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size)

    ## Test data
    test_dataset = TensorDataset(Tensor(test_data).float(), Tensor(test_labels).long())
    test_loader = DataLoader(test_dataset, shuffle=False, batch_size=test_labels.size)

    ## Valid data
    valid_dataset = TensorDataset(Tensor(valid_data).float(), Tensor(valid_labels).long())
    valid_loader = DataLoader(valid_dataset, shuffle=False, batch_size=valid_labels.size)

    return train_loader, valid_loader, test_loader

class Transcript(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.logfile = open(filename, "a+")

    def write(self, message):
        self.terminal.write(message)
        self.logfile.write(message)

    def flush(self):
        # this flush method is needed for python 3 compatibility.
        # this handles the flush command by doing nothing.
        # you might want to specify some extra behavior here.
        pass

def log_start(filename):
    """Start transcript, appending print output to given filename"""
    sys.stdout = Transcript(filename)

def log_stop():
    """Stop transcript and return print functionality to normal"""
    sys.stdout.logfile.close()
    sys.stdout = sys.stdout.terminal

def get_data(bs_train,bs_test):
    train_dataset = torchvision.datasets.CIFAR10(root='data/',
                                                 train=True,
                                                 transform=transforms.ToTensor(),
                                                 download=True)

    test_dataset = torchvision.datasets.CIFAR10(root='data/',
                                                train=False,
                                                transform=transforms.ToTensor())

    train_dataset, valid_dataset = torch.utils.data.random_split(train_dataset, [48000,2000])

    train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                               batch_size=bs_train,
                                               shuffle=True)

    valid_loader = torch.utils.data.DataLoader(dataset=valid_dataset,
                                              batch_size=bs_test,
                                              shuffle=False)

    test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                              batch_size=bs_test,
                                              shuffle=False)

    return train_loader, valid_loader, test_loader


# if __name__ == '__main__':
#     train_loader, _, _ = get_data(2, 2)
#     for data, target in train_loader:
#         print(data.shape)
#         print(target.shape)
#         break