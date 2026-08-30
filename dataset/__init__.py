import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from .medical_dataset import generation_train, generation_eval
from .classification_dataset import ClassificationDataset


def create_dataset(dataset, tokenizer, args):
    transform_train = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(args.image_size),
        transforms.RandomRotation(degrees=5),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225),
        ),
    ])

    transform_test = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225),
        ),
    ])

    if dataset == "generation_iu_xray":
        train_dataset = generation_train(
            transform=transform_train,
            image_root=args.image_dir,
            ann_root=args.ann_path,
            tokenizer=tokenizer,
            dataset="iu_xray",
            args=args,
        )
        val_dataset = generation_eval(
            transform=transform_test,
            image_root=args.image_dir,
            ann_root=args.ann_path,
            tokenizer=tokenizer,
            split="val",
            dataset="iu_xray",
            args=args,
        )
        test_dataset = generation_eval(
            transform=transform_test,
            image_root=args.image_dir,
            ann_root=args.ann_path,
            tokenizer=tokenizer,
            split="test",
            dataset="iu_xray",
            args=args,
        )
        return train_dataset, val_dataset, test_dataset

    if dataset == "generation_mimic_cxr":
        train_dataset = generation_train(
            transform=transform_train,
            image_root=args.image_dir,
            ann_root=args.ann_path,
            tokenizer=tokenizer,
            dataset="mimic_cxr",
            args=args,
        )
        val_dataset = generation_eval(
            transform=transform_test,
            image_root=args.image_dir,
            ann_root=args.ann_path,
            tokenizer=tokenizer,
            split="val",
            dataset="mimic_cxr",
            args=args,
        )
        test_dataset = generation_eval(
            transform=transform_test,
            image_root=args.image_dir,
            ann_root=args.ann_path,
            tokenizer=tokenizer,
            split="test",
            dataset="mimic_cxr",
            args=args,
        )
        return train_dataset, val_dataset, test_dataset

    raise ValueError(f"Unsupported dataset: {dataset}")


def create_dataset_test(dataset, tokenizer, args):
    transform_test = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225),
        ),
    ])

    if dataset == "generation_iu_xray":
        test_dataset = generation_eval(
            transform=transform_test,
            image_root=args.image_dir,
            ann_root=args.ann_path,
            tokenizer=tokenizer,
            split="test",
            dataset="iu_xray",
            args=args,
        )
        return test_dataset

    if dataset == "generation_mimic_cxr":
        test_dataset = generation_eval(
            transform=transform_test,
            image_root=args.image_dir,
            ann_root=args.ann_path,
            tokenizer=tokenizer,
            split="test",
            dataset="mimic_cxr",
            args=args,
        )
        return test_dataset

    raise ValueError(f"Unsupported dataset: {dataset}")


def create_classification_dataset(args):
    transform_train = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(args.image_size),
        transforms.RandomRotation(degrees=5),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225),
        ),
    ])

    transform_test = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225),
        ),
    ])

    train_dataset = ClassificationDataset(
        transform=transform_train,
        image_root=args.image_dir,
        ann_path=args.ann_path,
        split="train",
        num_classes=args.num_classes,
    )
    val_dataset = ClassificationDataset(
        transform=transform_test,
        image_root=args.image_dir,
        ann_path=args.ann_path,
        split="val",
        num_classes=args.num_classes,
    )
    test_dataset = ClassificationDataset(
        transform=transform_test,
        image_root=args.image_dir,
        ann_path=args.ann_path,
        split="test",
        num_classes=args.num_classes,
    )
    return train_dataset, val_dataset, test_dataset


def create_sampler(datasets, shuffles, num_tasks, global_rank):
    samplers = []
    for dataset, shuffle in zip(datasets, shuffles):
        sampler = torch.utils.data.DistributedSampler(
            dataset,
            num_replicas=num_tasks,
            rank=global_rank,
            shuffle=shuffle,
        )
        samplers.append(sampler)
    return samplers


def create_loader(datasets, samplers, batch_size, num_workers, is_trains, collate_fns):
    loaders = []

    for dataset, sampler, bs, n_worker, is_train, collate_fn in zip(
        datasets, samplers, batch_size, num_workers, is_trains, collate_fns
    ):
        if is_train:
            shuffle = sampler is None
            drop_last = True
        else:
            shuffle = False
            drop_last = False

        loader = DataLoader(
            dataset,
            batch_size=bs,
            num_workers=n_worker,
            pin_memory=True,
            sampler=sampler,
            shuffle=shuffle,
            collate_fn=collate_fn,
            drop_last=drop_last,
        )
        loaders.append(loader)

    return loaders