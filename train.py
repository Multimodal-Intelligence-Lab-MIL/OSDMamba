import os
import sys
import time
import math
import argparse
import datetime
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from dynamic_network_architectures.initialization.weight_init import InitWeights_He, init_last_bn_before_add_to_0
from torchvision import transforms

from metrics import *
from seg_models import *
from dataset import get_dataloaders_for_training
from logger_utils import CSVWriter, write_dict_to_json
from stnet3 import STNet
from torch.optim.lr_scheduler import LRScheduler
# from WTConv import *
from swinumamba_idea_2 import SwinUMamba,load_pretrained_ckpt,_init_global
from torch.nn.parallel import DataParallel
import segmentation_models_pytorch as smp
# from OFU import *
# from module.SwinUMamba import SwinUMamba, load_pretrained_ckpt
# from module.SwinUMambaD import SwinUMambaD
# from UnetResdecoder_ori import SwinUMambaD,load_pretrained_ckpt
# from UnetResdecoder_LightWeight import SwinUMambaD,load_pretrained_ckpt
# from UnetResdecoder_sep import SwinUMambaD,load_pretrained_ckpt
# from SwinUMamba_enha_EGA_head_decoder import SwinUMamba,load_pretrained_ckpt
from segmentation_models_pytorch import losses
# from get_class_weight import get_class_weight
def structure_loss(self, pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    return (wbce + wiou).mean()
class PolynomialLR(LRScheduler):
    """
    PolynomialLR class for the polynomial learning rate scheduler
    学习率调整器

    ----------
    Attributes
    ----------
    optimizer : object
        object of type optimizer
    max_epochs : int
        maximum number of epochs for which optimization needs to be run
        需要运行优化的最大epoch
    power : float
        the power term in the polynomial learning rate scheduler (default: 0.9)
    last_epoch : int
        last epoch in the optimization (default: -1)
         优化中的最后一个epoch（默认值 ：-1）
    min_lr : float
        minimum value for the learning rate (default: 1e-6)
        学习率的最小值（《默认值：-1）
    """

    def __init__(self, optimizer, max_epochs, power=0.9, last_epoch=-1, min_lr=1e-6):
        self.power = power
        self.max_epochs = max_epochs
        self.min_lr = min_lr  # avoid zero lr
        super(PolynomialLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        #学习率的计算
        return [
            max(
                base_lr * (1 - self.last_epoch / self.max_epochs) ** self.power,
                self.min_lr,
            )
            for base_lr in self.base_lrs
        ]


def validation_loop(dataset_loader, model, ce_loss, device):
    #验证过程
    """
    ---------
    Arguments
    ---------
    dataset_loader : object
        object of type dataloader
    model : object
        object of type model
    ce_loss : object
        object of type cross entropy loss
    device : str
        device on which training needs to be run

    -------
    Returns
    -------
    (valid_loss, valid_acc, valid_IOU) : tuple
        a tuples of torch floats of mean loss, mean accuracy, mean IoU for the validation set
    """
    model.eval() #设置为评估模式
    size = len(dataset_loader.dataset)
    num_batches = len(dataset_loader) #batch
    valid_loss, valid_acc, valid_IOU = 0, 0, 0 #验证损失，精度，IOU
    # torch.no_gard: 无梯度计算的推理
    # 临时禁用在其代码块内进行的所有操作的梯度计算
    with torch.no_grad():
        for image, label in dataset_loader:
            image = image.to(device, dtype=torch.float)
            label = label.to(device, dtype=torch.long)

            pred_logits = model(image)
            loss_fl = losses.FocalLoss(mode='multiclass', alpha=0.25)
            # loss_fl = losses.FocalLoss(mode='multiclass')
            loss_jd = losses.JaccardLoss(mode='multiclass')
            # valid_loss += ce_loss(pred_logits, label)
            valid_loss += loss_fl(pred_logits,  label) + loss_jd(pred_logits,  label)

            pred_probs = F.softmax(pred_logits, dim=1)
            pred_label = torch.argmax(pred_probs, dim=1)

            valid_acc += compute_mean_pixel_acc(label, pred_label)
            print(compute_class_IOU(label, pred_label, num_classes=5))
            valid_IOU += compute_mean_IOU(label, pred_label)

    valid_loss /= num_batches
    valid_acc /= num_batches
    valid_IOU /= num_batches
    return valid_loss, valid_acc, valid_IOU


def train_loop(dataset_loader, model, ce_loss, optimizer, device):
    """
    ---------
    Arguments
    ---------
    dataset_loader : object
        object of type dataloader
    model : object
        object of type model
    ce_loss : object
        object of type cross entropy loss
    optimizer : object
        object of type optimizer
    device : str
        device on which training needs to be run

    -------
    Returns
    -------
    train_loss : torch float
        mean loss for the training set
    """
    model.train()#设置为训练模式
    size = len(dataset_loader.dataset)
    num_batches = len(dataset_loader)
    train_loss = 0

    for image, label in dataset_loader:
        image = image.to(device, dtype=torch.float)
        label = label.to(device, dtype=torch.long)
        optimizer.zero_grad() #梯度清零

        pred_logits = model(image)
        # loss = ce_loss(pred_logits, label)
        # loss = losses.JaccardLoss(mode='multiclass')
        loss_fl = losses.FocalLoss(mode='multiclass', alpha=0.25)
        # loss_fl = losses.FocalLoss(mode='multiclass')
        loss_jd = losses.JaccardLoss(mode='multiclass')
        loss_ce = torch.nn.CrossEntropyLoss()
        # loss = loss_fl(pred_logits,  label) + loss_jd(pred_logits,  label)
        loss = loss_ce(pred_logits,  label)
        optimizer.zero_grad()
        # Backpropagation
        #反向传播，计算梯度
        loss.backward()
        #更新模型参数
        optimizer.step()

        train_loss += loss
    train_loss /= num_batches
    return train_loss




def batch_train(FLAGS):
    #创建必须文件
    dir_path = os.path.join(FLAGS.dir_model, FLAGS.which_model)
    if not os.path.isdir(dir_path):
        os.makedirs(dir_path)
        print(f"created directory : {dir_path}")
    csv_writer = CSVWriter(
        file_name=os.path.join(dir_path, "train_metrics.csv"),
        column_names=["epoch", "train_loss", "valid_loss", "valid_acc", "valid_IOU"],
    )

    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset_loader, valid_dataset_loader = get_dataloaders_for_training(
        FLAGS.dir_dataset,
        FLAGS.batch_size,
        random_state=FLAGS.random_state,
    )

    if FLAGS.which_model == "resnet_18_deeplab_v3+_f_j":
        oil_spill_seg_model = ResNet18DeepLabV3Plus(
            num_classes=FLAGS.num_classes, pretrained=bool(FLAGS.pretrained)
        )
    elif FLAGS.which_model == "resnet_34_deeplab_v3+":
        oil_spill_seg_model = ResNet34DeepLabV3Plus(
            num_classes=FLAGS.num_classes, pretrained=bool(FLAGS.pretrained)
        )
    elif FLAGS.which_model == "resnet_50_deeplab_v3+":
        oil_spill_seg_model = ResNet50DeepLabV3Plus(
            num_classes=FLAGS.num_classes, pretrained=bool(FLAGS.pretrained)
        )
    elif FLAGS.which_model == "resnet_101_deeplab_v3+":
        oil_spill_seg_model = ResNet101DeepLabV3Plus(
            num_classes=FLAGS.num_classes, pretrained=bool(FLAGS.pretrained)
        )
    elif FLAGS.which_model == "efficientnet_v2_s_deeplab_v3":
        oil_spill_seg_model = EfficientNetSDeepLabV3(
            num_classes=FLAGS.num_classes, pretrained=bool(FLAGS.pretrained)
        )
    elif FLAGS.which_model == "efficientnet_v2_m_deeplab_v3":
        oil_spill_seg_model = EfficientNetMDeepLabV3(
            num_classes=FLAGS.num_classes, pretrained=bool(FLAGS.pretrained)
        )
    elif FLAGS.which_model == "efficientnet_v2_l_deeplab_v3":
        oil_spill_seg_model = EfficientNetLDeepLabV3(
            num_classes=FLAGS.num_classes, pretrained=bool(FLAGS.pretrained)
        )
    elif FLAGS.which_model == "linknet":
        oil_spill_seg_model = smp.Linknet(
            # encoder_name = "resnet34",
            encoder_weights = "imagenet",
            in_channels = 3,
            classes = 5,
        ).cuda()
    elif FLAGS.which_model == "swinumamba_idea_2":
        # vss_args = dict(
        #     in_chans=3,
        #     patch_size=4,
        #     depths=[2, 2, 9, 2],
        #     dims=96,
        #     drop_path_rate=0.2
        # )
        #
        # decoder_args = dict(
        #     num_classes=5,
        #     deep_supervision=True,
        #     features_per_stage=[96, 192, 384, 768],
        #     drop_path_rate=0.2,
        #     d_state=16,
        # )
        # model2 = SwinUMambaD(vss_args, decoder_args).to('cuda')
        _init_global()
        model2 = SwinUMamba().cuda()
        model2 = load_pretrained_ckpt(model2)
        # model2.apply(InitWeights_He(1e-2))
        # model2.apply(init_last_bn_before_add_to_0)
        oil_spill_seg_model = model2
    elif FLAGS.which_model == "mfmsnet":
        from IS2D_models.mfmsnet import MFMSNet
        oil_spill_seg_model = MFMSNet().cuda()
        # oil_spill_seg_model = load_pretrained_ckpt(oil_spill_seg_model)
    elif FLAGS.which_model == "stnet3":
        oil_spill_seg_model = STNet(num_class=5, channel_list=[64, 128, 256, 512], transform_feat=128, layer_num=4).cuda()
        oil_spill_seg_model = load_pretrained_ckpt(oil_spill_seg_model)
    elif FLAGS.which_model == "swinumambaD_sep_alpha025":
        vss_args = dict(
            in_chans=3,
            patch_size=4,
            depths=[2, 2, 9, 2],
            dims=96,
            drop_path_rate=0.2
        )

        decoder_args = dict(
            num_classes=5,
            deep_supervision=True,
            features_per_stage=[96, 192, 384, 768],
            drop_path_rate=0.2,
            d_state=16,
        )
        device_ids = [0, 1]
        model2 = SwinUMambaD(vss_args, decoder_args).to('cuda')
        model2 = load_pretrained_ckpt(model2)
        oil_spill_seg_model = model2
        
    else:
        print("model not yet implemented, so exiting")
        sys.exit(0)
    # oil_spill_seg_model.to(device)

    if FLAGS.which_optimizer == "sgd":
        optimizer = torch.optim.SGD(
            oil_spill_seg_model.parameters(),
            lr=FLAGS.learning_rate,
            momentum=0.9,
            weight_decay=FLAGS.weight_decay,
        )
        lr_scheduler = PolynomialLR(
            optimizer,
            FLAGS.num_epochs + 1,
            power=0.9,
        )
        # optimizer = nn.DataParallel(optimizer)
        # optimizer.module.step()
    elif FLAGS.which_optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            oil_spill_seg_model.parameters(),
            lr=FLAGS.learning_rate,
            weight_decay=FLAGS.weight_decay,
        )

    # ce_loss = torch.nn.CrossEntropyLoss()
    # ce_loss = losses.JaccardLoss(mode='multiclass')
    loss_ce = torch.nn.CrossEntropyLoss()
    loss_fl = losses.FocalLoss(mode='multiclass', alpha=0.25)
    loss_jd = losses.JaccardLoss(mode='multiclass')
    ce_loss =  loss_ce
    # ce_loss = 0
    print(f"\ntraining oil spill segmentation model: {FLAGS.which_model}\n")
    write_dict_to_json(os.path.join(dir_path, "params.json"), vars(FLAGS))
    for epoch in range(1, FLAGS.num_epochs + 1):
        t_1 = time.time()
        train_loss = train_loop(
            train_dataset_loader, oil_spill_seg_model, ce_loss, optimizer, device
        )
        t_2 = time.time()
        print("-" * 100)
        print(
            f"Epoch : {epoch}/{FLAGS.num_epochs}, time: {(t_2-t_1):.2f} sec., train loss: {train_loss:.5f}"
        )
        valid_loss, valid_acc, valid_IOU = validation_loop(
            valid_dataset_loader, oil_spill_seg_model, ce_loss, device
        )
        print(
            f"validation loss: {valid_loss:.5f}, validation accuracy: {valid_acc:.5f}, validation IOU: {valid_IOU:.5f}"
        )
        csv_writer.write_row(
            [
                epoch,
                np.around(train_loss.cpu().detach().numpy(), 5),
                np.around(valid_loss.cpu().detach().numpy(), 5),
                round(valid_acc, 5),
                round(valid_IOU, 5),
            ]
        )
        torch.save(
            oil_spill_seg_model.state_dict(),
            os.path.join(dir_path, f"oil_spill_seg_{FLAGS.which_model}_{epoch}.pt"),
        )
        if FLAGS.which_optimizer == "sgd":
            lr_scheduler.step()
    print("Training complete!!!!")
    csv_writer.close()
    return


def main():
    dir_dataset = (
        "/home/sc1321/FileRecive/HTSM_Oil_Spill_Segmentation/Oil Spill Detection Dataset"
    )
    learning_rate = 1e-2
    weight_decay = 1e-4
    which_optimizer = "adamw"
    num_epochs = 200
    batch_size = 10
    num_classes = 5
    # which_model = "swinumambaD_sep_convssm_all"
    # which_model = "efficientnet_v2_m_deeplab_v3"
    which_model = "linknet"
    # which_model = "resnet_18_deeplab_v3+_f_j"
    dir_model = os.getcwd()
    list_model_choices = [
        "resnet_18_deeplab_v3+",
        "resnet_34_deeplab_v3+",
        "resnet_50_deeplab_v3+",
        "resnet_101_deeplab_v3+",
        "efficientnet_v2_s_deeplab_v3",
        "efficientnet_v2_m_deeplab_v3",
        "efficientnet_v2_l_deeplab_v3",
        "swinumamba_sigle_EGA"
    ]

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--dir_dataset",
        default=dir_dataset,
        type=str,
        help="full directory path to the dataset",
    )

    parser.add_argument(
        "--pretrained",
        default=1,
        type=int,
        choices=[0, 1],
        help="use pretrained encoder (1:True, 0:False)",
    )

    parser.add_argument(
        "--random_state",
        default=3,
        type=int,
        help="random state to be used to split dataset into train and validation sets",
    )

    parser.add_argument(
        "--which_optimizer",
        default=which_optimizer,
        type=str,
        choices=["sgd", "adamw"],
        help="optimizer to be used for learning",
    )
    parser.add_argument(
        "--learning_rate",
        default=learning_rate,
        type=float,
        help="learning rate (1e-4 for AdamW and 1e-2 for SGD)",
    )
    parser.add_argument(
        "--weight_decay", default=weight_decay, type=float, help="weight decay"
    )
    parser.add_argument(
        "--num_epochs", default=num_epochs, type=int, help="number of epochs to train"
    )
    parser.add_argument(
        "--batch_size",
        default=batch_size,
        type=int,
        help="number of samples in a batch",
    )

    parser.add_argument(
        "--num_classes",
        default=num_classes,
        type=int,
        help="number of semantic classes in the dataset",
    )

    parser.add_argument(
        "--which_model",
        default=which_model,
        type=str,
        choices=list_model_choices,
        help="which model to train",
    )
    parser.add_argument(
        "--dir_model",
        default=dir_model,
        type=str,
        help="base directory where to save the directory with trained checkpoint model files",
    )

    FLAGS, unparsed = parser.parse_known_args()
    batch_train(FLAGS)
    return


if __name__ == "__main__":
    main()
