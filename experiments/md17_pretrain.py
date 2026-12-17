import os
import sys
import shutil
import argparse

import torch
import torch.nn as nn
from tqdm import tqdm
import yaml
from torch_geometric.data import DataLoader
from torch_geometric.nn.pool import global_mean_pool
from easydict import EasyDict
import wandb

sys.path.append('./')

from datasets.md17 import MD17Traj
from models.EGTN import EGTN
from models.pretrain import GeometryHead
from models.geometry import (
    N_FEATURES,
    build_geometry_structure,
    move_structure,
    compute_temporal_geometry,
)
from diffusion.GeoTDM import GeoTDM, ModelMeanType, ModelVarType, LossType
from utils.misc import set_seed

os.environ["WANDB__SERVICE_WAIT"] = "300"
torch.multiprocessing.set_sharing_strategy('file_system')


def geometry_loss(denoise_network, head, diffusion, data, structure, cfg, norm, device,
                  generator=None):
    """One forward pass of F' = H' o F_backbone on a batch.

    :param data: PyG batch with x [BN,3,span], v [BN,3,span]
    :return: (loss, per_channel_mse) scalars, loss is mean over graphs
    """
    tot_len = cfg.tot_len
    x_start = data.x[..., :tot_len]  # [BN,3,T]
    v = data.v[..., :tot_len]  # [BN,3,T]
    batch = data.batch

    x = diffusion.project_to_subspace(x_start, batch)
    if generator is None:
        noise = torch.randn_like(x_start)
    else:
        noise = torch.randn(x_start.shape, generator=generator, device=x_start.device)
    noise = diffusion.project_to_subspace(noise, batch)

    n_graph = int(batch.max().item()) + 1
    if generator is None:
        t_graph = torch.randint(0, diffusion.num_timesteps, size=(n_graph,), device=device)
    else:
        t_graph = torch.randint(0, diffusion.num_timesteps, size=(n_graph,),
                                generator=generator, device=device)
    t = t_graph[batch]  # [BN]

    x_t = diffusion.q_sample(x, t, noise=noise)  # [BN,3,T]
    _, h_out = denoise_network(diffusion_t=t, x=x_t, h=data.h, edge_index=data.edge_index,
                               edge_attr=data.edge_attr, batch=batch)  # [BN,H,T]
    pred = head(h_out)  # [BN,T,tau,M]

    if generator is None:
        target = compute_temporal_geometry(x_start, v, structure, batch, cfg.tau, cfg.sigma)
    else:
        tgt_noise = torch.randn(v.shape, generator=generator, device=v.device)
        target = compute_temporal_geometry(x_start, v, structure, batch, cfg.tau, cfg.sigma,
                                           noise=tgt_noise)
    target = (target - norm[0]) / norm[1]  # [BN,T,tau,M]

    err = (pred - target) ** 2  # [BN,T,tau,M]
    per_node = err.mean(dim=(1, 2, 3))  # [BN]
    loss = global_mean_pool(per_node, batch).mean()  # []
    per_channel = err.mean(dim=(0, 1, 2))  # [M]
    return loss, per_channel


def main():
    parser = argparse.ArgumentParser(description='GeoTDM geometry-dynamics pretraining')
    parser.add_argument('--pretrain_yaml_file', type=str,
                        help='path of the pretrain yaml file',
                        default='configs/md17_pretrain.yaml')
    args = parser.parse_args()
    print(args)

    with open(args.pretrain_yaml_file, 'r') as f:
        params = yaml.safe_load(f)
    config = EasyDict(params)
    cfg = config.pretrain

    output_path = os.path.join(cfg.output_base_path, cfg.exp_name)
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    shutil.copy(args.pretrain_yaml_file, output_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(cfg.seed)

    dataset_train = MD17Traj(**config.data.train)
    dataset_val = MD17Traj(**config.data.val)

    dataloader_train = DataLoader(dataset_train, batch_size=cfg.batch_size,
                                  shuffle=True, pin_memory=True)
    dataloader_val = DataLoader(dataset_val, batch_size=cfg.eval_batch_size,
                                shuffle=False, pin_memory=True)

    # Molecule structure (bonds / angles / dihedrals), shared by all clips
    item0 = dataset_train[0]
    structure = build_geometry_structure(item0.edge_index, item0.edge_attr, item0.h.size(0))
    structure = move_structure(structure, device)
    print(f"Geometry structure: bonds={tuple(structure['bond'].shape)}, "
          f"angles={tuple(structure['angle'].shape)}, "
          f"dihedrals={tuple(structure['dihedral'].shape)}")

    denoise_network = EGTN(**config.denoise_model).to(device)
    head = GeometryHead(hidden_dim=config.denoise_model.hidden_dim, tau=cfg.tau,
                        n_features=N_FEATURES, head_dim=cfg.head_dim,
                        act_fn=config.denoise_model.act_fn).to(device)
    diffusion = GeoTDM(denoise_network=denoise_network,
                       model_mean_type=ModelMeanType.EPSILON,
                       model_var_type=ModelVarType.FIXED_LARGE,
                       loss_type=LossType.MSE,
                       device=device,
                       rescale_timesteps=False,
                       **config.diffusion)

    optimizer = torch.optim.Adam(list(denoise_network.parameters()) + list(head.parameters()),
                                 lr=cfg.lr)

    norm_mean = torch.tensor(cfg.norm_mean, dtype=torch.float32, device=device).view(1, 1, 1, -1)
    norm_std = torch.tensor(cfg.norm_std, dtype=torch.float32, device=device).view(1, 1, 1, -1)
    norm = (norm_mean, norm_std)

    if config.wandb.no_wandb:
        mode = 'disabled'
    else:
        mode = 'online'
    wandb.init(entity=config.wandb.wandb_usr, name=cfg.exp_name, project=config.wandb.project,
               config=params, settings=wandb.Settings(_disable_stats=True), mode=mode)
    wandb.save('*.txt')

    num_epochs = cfg.num_epochs
    tot_step = 0
    best_val_loss = float('inf')
    progress_bar = tqdm(total=num_epochs)
    diverged = False

    for epoch in range(1, num_epochs + 1):
        progress_bar.set_description(f"Epoch {epoch}")
        denoise_network.train()
        head.train()

        train_loss_epoch, counter = 0.0, 0
        for step, data in enumerate(dataloader_train):
            tot_step += 1
            data = data.to(device)

            loss, per_channel = geometry_loss(denoise_network, head, diffusion, data, structure,
                                              cfg, norm, device)
            if not torch.isfinite(loss):
                print(f'Non-finite training loss at epoch {epoch}, step {tot_step}; stopping.')
                wandb.log({"Non-finite loss step": tot_step}, commit=True, step=tot_step)
                diverged = True
                break

            loss_val = loss.item()
            if tot_step % cfg.log_every_step == 0:
                wandb.log({"Step train loss": loss_val}, commit=True, step=tot_step)
                progress_bar.set_postfix({'loss': loss_val, 'step': tot_step})

            train_loss_epoch += loss_val * int(data.batch.max().item() + 1)
            counter += int(data.batch.max().item() + 1)

            loss.backward()
            nn.utils.clip_grad_norm_(list(denoise_network.parameters()) + list(head.parameters()), 1.0)
            optimizer.step()
            optimizer.zero_grad()

        if diverged:
            break

        wandb.log({"Epoch train loss": train_loss_epoch / max(counter, 1)}, commit=True)

        # Validation
        if epoch % cfg.eval_every_epoch == 0 and epoch != 0:
            print(f'Validating at epoch {epoch}')
            denoise_network.eval()
            head.eval()
            gen = torch.Generator(device=device).manual_seed(cfg.val_seed)
            val_loss_sum, val_counter = 0.0, 0
            val_channel_sum = torch.zeros(N_FEATURES, device=device)
            with torch.no_grad():
                for step, data in enumerate(dataloader_val):
                    data = data.to(device)
                    loss, per_channel = geometry_loss(denoise_network, head, diffusion, data,
                                                      structure, cfg, norm, device, generator=gen)
                    n = int(data.batch.max().item() + 1)
                    val_loss_sum += loss.item() * n
                    val_channel_sum += per_channel * n
                    val_counter += n
            val_loss = val_loss_sum / max(val_counter, 1)
            val_channels = (val_channel_sum / max(val_counter, 1)).tolist()
            print(f'Val loss: {val_loss}')
            wandb.log({"Val loss": val_loss}, commit=False)
            wandb.log({"Val loss bond": val_channels[0],
                       "Val loss angle": val_channels[1],
                       "Val loss dihedral": val_channels[2]}, commit=True)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({'backbone': denoise_network.state_dict(),
                            'head': head.state_dict()},
                           os.path.join(output_path, 'ckpt_best.pt'))

        # Save model
        if cfg.save_model:
            if epoch % cfg.save_every_epoch == 0:
                torch.save({'backbone': denoise_network.state_dict(),
                            'head': head.state_dict()},
                           os.path.join(output_path, f'ckpt_{epoch}.pt'))
            torch.save({'backbone': denoise_network.state_dict(),
                        'head': head.state_dict()},
                       os.path.join(output_path, 'ckpt_last.pt'))

        progress_bar.update(1)

    progress_bar.close()
    wandb.finish()
    print('Pretraining finished.' if not diverged else 'Pretraining stopped early (non-finite loss).')


if __name__ == '__main__':
    main()
