import multiprocessing
from torch.utils.data import DataLoader


def create_dataloaders(train_dataset, test_dataset, batch_size=100):
    """Create train and test dataloaders for CIFAR10"""
    num_workers = multiprocessing.cpu_count() - 1
    print("Num workers:", num_workers)
    
    train_dataloader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers
    )
    
    test_dataloader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers
    )
    
    return train_dataloader, test_dataloader