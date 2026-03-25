import os
import torch
from tqdm import tqdm
import numpy as np
import gc  # <--- 新增：引入垃圾回收模块

# --------------------------------------------------------------------------------------------#
#   【修改点】关键修复！
#   从 utils.utils_metrics 导入修正后的 Loss 函数 (支持 ignore_index=num_classes)
#   不要从 nets.deeplabv3_training 导入，因为那里的 CE_Loss 可能使用默认的 255 忽略值导致报错
# --------------------------------------------------------------------------------------------#
from utils.utils_metrics import CE_Loss, Dice_loss, Focal_Loss, f_score


def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']


def fit_one_epoch(model_train, model, loss_history, eval_callback, optimizer, epoch, epoch_step, epoch_step_val, gen,
                  gen_val, Epoch, cuda, dice_loss, focal_loss, cls_weights, num_classes, fp16, scaler, save_period,
                  save_dir, local_rank=0):
    total_loss = 0
    total_f_score = 0

    if local_rank == 0:
        print('Start Train')
        pbar = tqdm(total=epoch_step, desc=f'Epoch {epoch + 1}/{Epoch}', postfix=dict, mininterval=0.3)

    model_train.train()
    for iteration, batch in enumerate(gen):
        if iteration >= epoch_step:
            break
        imgs, pngs, labels = batch

        with torch.no_grad():
            weights = torch.from_numpy(cls_weights)
            if cuda:
                imgs = imgs.cuda(local_rank)
                pngs = pngs.cuda(local_rank)
                labels = labels.cuda(local_rank)
                weights = weights.cuda(local_rank)

        optimizer.zero_grad()

        # ----------------------------------------------------------------------#
        #   Mixup 数据增强逻辑
        # ----------------------------------------------------------------------#
        r = np.random.rand(1)
        use_mixup = False

        if r < 0.5 and imgs.size(0) > 1:
            use_mixup = True
            lam = np.random.beta(1.0, 1.0)
            index = torch.randperm(imgs.size(0)).cuda(local_rank) if cuda else torch.randperm(imgs.size(0))

            mixed_imgs = lam * imgs + (1 - lam) * imgs[index, :]

            labels_a, labels_b = labels, labels[index]
            pngs_a, pngs_b = pngs, pngs[index]

            inputs = mixed_imgs
        else:
            inputs = imgs

        # ----------------------#
        #   前向传播
        # ----------------------#
        if not fp16:
            outputs = model_train(inputs)

            # ----------------------#
            #   计算损失
            # ----------------------#
            if use_mixup:
                # Loss A
                if focal_loss:
                    loss_a = Focal_Loss(outputs, pngs_a, weights, num_classes=num_classes)
                else:
                    loss_a = CE_Loss(outputs, pngs_a, weights, num_classes=num_classes)

                if dice_loss:
                    loss_a = loss_a + Dice_loss(outputs, labels_a)

                # Loss B
                if focal_loss:
                    loss_b = Focal_Loss(outputs, pngs_b, weights, num_classes=num_classes)
                else:
                    loss_b = CE_Loss(outputs, pngs_b, weights, num_classes=num_classes)

                if dice_loss:
                    loss_b = loss_b + Dice_loss(outputs, labels_b)

                loss = lam * loss_a + (1 - lam) * loss_b

            else:
                if focal_loss:
                    loss = Focal_Loss(outputs, pngs, weights, num_classes=num_classes)
                else:
                    loss = CE_Loss(outputs, pngs, weights, num_classes=num_classes)

                if dice_loss:
                    loss = loss + Dice_loss(outputs, labels)

            with torch.no_grad():
                _f_score = 0
                if not use_mixup:
                    _f_score = f_score(outputs, labels)

            loss.backward()
            optimizer.step()
        else:
            # fp16 模式
            from torch.cuda.amp import autocast
            with autocast():
                outputs = model_train(inputs)

                if use_mixup:
                    if focal_loss:
                        loss_a = Focal_Loss(outputs, pngs_a, weights, num_classes=num_classes)
                    else:
                        loss_a = CE_Loss(outputs, pngs_a, weights, num_classes=num_classes)
                    if dice_loss:
                        loss_a = loss_a + Dice_loss(outputs, labels_a)

                    if focal_loss:
                        loss_b = Focal_Loss(outputs, pngs_b, weights, num_classes=num_classes)
                    else:
                        loss_b = CE_Loss(outputs, pngs_b, weights, num_classes=num_classes)
                    if dice_loss:
                        loss_b = loss_b + Dice_loss(outputs, labels_b)

                    loss = lam * loss_a + (1 - lam) * loss_b
                else:
                    if focal_loss:
                        loss = Focal_Loss(outputs, pngs, weights, num_classes=num_classes)
                    else:
                        loss = CE_Loss(outputs, pngs, weights, num_classes=num_classes)
                    if dice_loss:
                        loss = loss + Dice_loss(outputs, labels)

                with torch.no_grad():
                    if not use_mixup:
                        _f_score = f_score(outputs, labels)
                    else:
                        _f_score = 0

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        total_loss += loss.item()
        total_f_score += _f_score.item() if not isinstance(_f_score, int) else _f_score

        if local_rank == 0:
            pbar.set_postfix(**{'total_loss': total_loss / (iteration + 1),
                                'f_score': total_f_score / (iteration + 1),
                                'lr': get_lr(optimizer)})
            pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print('Finish Train')
        print('Start Validation')
        pbar = tqdm(total=epoch_step_val, desc=f'Epoch {epoch + 1}/{Epoch}', postfix=dict, mininterval=0.3)

    # ========================================================= #
    #   新增：强制清空 Python 垃圾内存和显存碎片，防止虚拟内存死锁
    # ========================================================= #
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # ========================================================= #

    model_train.eval()
    for iteration, batch in enumerate(gen_val):
        if iteration >= epoch_step_val:
            break
        imgs, pngs, labels = batch
        with torch.no_grad():
            weights = torch.from_numpy(cls_weights)
            if cuda:
                imgs = imgs.cuda(local_rank)
                pngs = pngs.cuda(local_rank)
                labels = labels.cuda(local_rank)
                weights = weights.cuda(local_rank)

            outputs = model_train(imgs)
            if focal_loss:
                loss = Focal_Loss(outputs, pngs, weights, num_classes=num_classes)
            else:
                loss = CE_Loss(outputs, pngs, weights, num_classes=num_classes)

            if dice_loss:
                loss = loss + Dice_loss(outputs, labels)

            _f_score = f_score(outputs, labels)

            total_loss += loss.item()
            total_f_score += _f_score.item()

        if local_rank == 0:
            pbar.set_postfix(**{'val_loss': total_loss / (epoch_step + iteration + 1),
                                'f_score': total_f_score / (epoch_step + iteration + 1),
                                'lr': get_lr(optimizer)})
            pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print('Finish Validation')
        loss_history.append_loss(epoch + 1, total_loss / epoch_step, total_loss / epoch_step_val)
        eval_callback.on_epoch_end(epoch + 1, model_train)
        print('Epoch:' + str(epoch + 1) + '/' + str(Epoch))
        print('Total Loss: %.3f || Val Loss: %.3f ' % (total_loss / epoch_step, total_loss / epoch_step_val))

        if (epoch + 1) % save_period == 0 or epoch + 1 == Epoch:
            torch.save(model.state_dict(), os.path.join(save_dir, "ep%03d-loss%.3f-val_loss%.3f.pth" % (
                epoch + 1, total_loss / epoch_step, total_loss / epoch_step_val
            )))

        if len(loss_history.val_loss) <= 1 or (total_loss / epoch_step_val) <= min(loss_history.val_loss):
            print('Save best model to best_epoch_weights.pth')
            torch.save(model.state_dict(), os.path.join(save_dir, "best_epoch_weights.pth"))

        torch.save(model.state_dict(), os.path.join(save_dir, "last_epoch_weights.pth"))