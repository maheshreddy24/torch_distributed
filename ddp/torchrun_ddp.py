import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
from utils import MyTrainDataset
import os


# def ddp_setup(rank, world_size):
#     """
#     Args:
#         rank: Unique identifier of each process
#         world_size: Total number of processes
#     """
#     os.environ["MASTER_ADDR"] = "localhost"
#     os.environ["MASTER_PORT"] = "12355"
#     # nccl: nvidia collective communication library 
#     init_process_group(backend = "nccl", rank = rank, world_size = world_size)

# torchrun will not need to explicitly pass all these
def ddp_setup():
    init_process_group(backend = "nccl")


class Trainer:
    def __init__(self, model, train_loader, optimizer, save_every, snapshot_path:str):
        self.save_every = save_every
        self.train_data = train_loader
        self.optimizer = optimizer
        # self.gpu_ids = gpu_ids
        self.gpu_ids = int(os.environ["LOCAL_RANK"]) # torchrun will give this
        self.model = model.to(self.gpu_ids)
        self.criterion = nn.CrossEntropyLoss()
        self.epoch_run = 0 # snapshot would want to know how many epochs we have run
        if os.path.exists(snapshot_path):
            print("Loading snapshot")
            self._load_snapshot(snapshot_path)
        self.model = DDP(self.model, device_ids = [self.gpu_ids])


    def _load_snapshot(self, snapshot_path):
        snapshot = torch.load(snapshot_path)
        self.model.load_state_dict(snapshot['MODEL_STATE'])
        self.epoch_run = snapshot["EPOCHS_RUN"]
        print(f"Resuming from epoch {self.epoch_run}")

    def _save_snapshot(self, epoch):
        snapshot_path = f'snapshot.pth'
        torch.save({
            "MODEL_STATE": self.model.module.parameters(),
            "EPOCHS_RUN": self.epoch_run
        }, snapshot_path)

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

    # def _save_checkpoint(self, epoch):
    #     ckp = self.model.module.state_dict() # the self.model is ddp now so to access the params u need to use self.model.modules
    #     torch.save(ckp, "checkpoint.pt")
    #     print(f"Epoch {epoch} | Training checkpoint saved at checkpoint.pt")

    def train(self, max_epochs):
        for epoch in range(self.epoch_run ,max_epochs):
            self._run_epoch(epoch)

            if self.gpu_ids == 0 and epoch % self.save_every == 0:
                self._save_snapshot(epoch)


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


def main(total_epochs, save_every, snapshot_path = "snapshot.pt"):
    ddp_setup()
    dataset, model, optimizer = load_train_objs()

    train_data = prepare_dataloader(
        dataset,
        batch_size=32,
    )

    trainer = Trainer( 
        model=model,
        train_loader=train_data,
        optimizer=optimizer,
        # gpu_ids=rank,
        save_every=save_every,
        snapshot_path = snapshot_path
    ) 

    trainer.train(total_epochs)
    destroy_process_group()


if __name__ == "__main__":
    import sys

    total_epochs = int(sys.argv[1])
    save_every = int(sys.argv[2])

    device = 0
    world_size = torch.cuda.device_count()
    # mp.spawn(main, args =(world_size, total_epochs, save_every), nprocs = world_size)
    
    main(device, total_epochs, save_every)