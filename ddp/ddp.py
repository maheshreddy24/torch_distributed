import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
from utils import MyTrainDataset
import os


def ddp_setup(rank, world_size):
    """
    Args:
        rank: Unique identifier of each process
        world_size: Total number of processes
    """
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    # nccl: nvidia collective communication library 
    init_process_group(backend = "nccl", rank = rank, world_size = world_size)



class Trainer:
    def __init__(self, model, train_loader, optimizer, gpu_ids, save_every):
        self.save_every = save_every
        self.train_data = train_loader
        self.optimizer = optimizer
        self.gpu_ids = gpu_ids
        self.model = model.to(self.gpu_ids)
        self.criterion = nn.CrossEntropyLoss()
        self.model = DDP(self.model, device_ids = [self.gpu_ids])

    def _run_batch(self, source, targets):
        self.optimizer.zero_grad()

        outputs = self.model(source)
        loss = self.criterion(outputs, targets)

        loss.backward()
        self.optimizer.step()

    def _run_epoch(self, epoch):
        self.model.train()

        b_sz = next(iter(self.train_data))[0].shape[0]

        print(
            f"[GPU {self.gpu_ids}] Epoch {epoch} | Batchsize: {b_sz} | Steps: {len(self.train_data)}"
        )

        for source, targets in self.train_data:
            source = source.to(self.gpu_ids)
            targets = targets.to(self.gpu_ids)

            self._run_batch(source, targets)

    def _save_checkpoint(self, epoch):
        ckp = self.model.module.state_dict() # the self.model is ddp now so to access the params u need to use self.model.modules
        torch.save(ckp, "checkpoint.pt")
        print(f"Epoch {epoch} | Training checkpoint saved at checkpoint.pt")

    def train(self, max_epochs):
        for epoch in range(max_epochs):
            self._run_epoch(epoch)

            if self.gpu_ids == 0 and epoch % self.save_every == 0:
                self._save_checkpoint(epoch)


def load_train_objs():
    train_set = MyTrainDataset(2048)

    # Example model
    model = nn.Linear(20, 10)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=1e-3,
    )

    return train_set, model, optimizer


def prepare_dataloader(dataset: Dataset, batch_size: int):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        pin_memory=True,
        shuffle=False,
        sampler = DistributedSampler(dataset)
    )


def main(rank:int, world_size:int, total_epochs, save_every):
    ddp_setup(rank, world_size)
    dataset, model, optimizer = load_train_objs()

    train_data = prepare_dataloader(
        dataset,
        batch_size=32,
    )

    trainer = Trainer( 
        model=model,
        train_loader=train_data,
        optimizer=optimizer,
        gpu_ids=rank,
        save_every=save_every,
    )

    trainer.train(total_epochs)
    destroy_process_group()


if __name__ == "__main__":
    import sys

    total_epochs = int(sys.argv[1])
    save_every = int(sys.argv[2])

    device = 0
    world_size = torch.cuda.device_count()
    mp.spawn(main, args =(world_size, total_epochs, save_every), nprocs = world_size)
    main(device, total_epochs, save_every)