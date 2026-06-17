from PIL import Image
import numpy as np
from einops import rearrange
from models.attention_layer import CrossAttentionLayer, SelfAttentionLayer, PositionEmbeddingSine
from utils.loss import FocalLoss, DiceLoss
import os
from models.adapter import *

class NAGL(nn.Module):
    def __init__(self, args):
        super(NAGL, self).__init__()
        self.args = args
        self.backbone_name = args.backbone_name

        os.environ["HTTP_PROXY"] = "http://10.99.248.16:10808"
        os.environ["HTTPS_PROXY"] = "http://10.99.248.16:10808"
        self.vision_encoder = torch.hub.load('facebookresearch/dinov2', args.backbone_name)

        self.hidden_dim = 384  # vits14
        self.d_scale = 14
        self.vision_encoder.eval()
        self.mask_downsample = nn.Conv2d(1, 1, kernel_size=self.d_scale, stride=self.d_scale, padding=1, bias=False)
        nn.init.constant_(self.mask_downsample.weight, 1.0)
        self.layer_norm = nn.LayerNorm(self.hidden_dim, elementwise_affine=False)
        self.nheads = 4
        self.pre_norm = False
        self.pe_layer = PositionEmbeddingSine(self.hidden_dim // 2, normalize=True)

        self.cross_entropy_loss = nn.CrossEntropyLoss()
        self.focal_loss = FocalLoss()
        self.dice_loss = DiceLoss()

        self.fa = FeatureTransformNet(self.hidden_dim, dropout=0.2)
        self.fa_loss = FocalMarginLoss(normal_w=1.0)

        self.learnable_proxies = nn.Embedding(args.num_learnable_proxies, self.hidden_dim)
        self.rm_ca, self.rm_sa = self.attention_module()

        self.nor_learnable_proxies = nn.Embedding(args.num_learnable_proxies, self.hidden_dim)
        self.nor_rm_ca, self.nor_rm_sa = self.attention_module()

        self.afl_ca, self.afl_sa = self.attention_module()

    def forward(self, args, query_image, query_mask, query_label, support_normal, support_abnormal, mode='train'):
        query_feat = self.feature_forward(query_image)
        target_size = int(query_feat[0].shape[-2] ** 0.5)

        if mode == 'train':
            q_mask = self.get_mask(query_mask, target_size)
            rev_q_mask = 1 - q_mask
        else:
            q_mask, rev_q_mask = None, None

        support_n_image, support_n_mask_ = support_normal
        support_n_feat = self.feature_forward(support_n_image)

        # s_ns = []
        # for i in range(len(query_feat)):
        #     n_pseudo_mask = self.nn_search(query_feat[i], support_n_feat[i])
        #     s_ns.append(n_pseudo_mask.squeeze(-1))
        # s_n = torch.stack(s_ns).mean(dim=0)

        s_ns = []
        q_feats = []
        n_feats = []
        for i in range(len(query_feat)):
            q_feat = self.fa(query_feat[i])
            n_feat = self.fa(support_n_feat[i])

            n_pseudo_mask = self.nn_search(q_feat, n_feat)
            s_ns.append(n_pseudo_mask.squeeze(-1))

            q_feats.append(q_feat)
            n_feats.append(n_feat)
        s_n = torch.stack(s_ns).mean(dim=0)

        # total_scores = 1-s_n
        # s_a = 1-s_n

        s_as = []
        for i in range(len(query_feat)):
            query_res_feat = self.get_res_feat(query_feat[i], support_n_feat[i])

            ab_res_proxies = self.attention_forward(self.rm_ca, self.rm_sa, self.learnable_proxies, query_feat[i], query_res_feat, q_mask)
            anomaly_proxies = self.attention_forward(self.afl_ca, self.afl_sa, ab_res_proxies, query_res_feat, query_feat[i], None).unsqueeze(1)
            a_out = self.nn_search(query_feat[i], anomaly_proxies, mode='mean')

            n_res_proxies = self.attention_forward(self.nor_rm_ca, self.nor_rm_sa, self.nor_learnable_proxies, query_feat[i], query_res_feat, rev_q_mask)
            nor_proxies = self.attention_forward(self.afl_ca, self.afl_sa, n_res_proxies, query_res_feat, query_feat[i], None).unsqueeze(1)
            s_out = self.nn_search(query_feat[i], nor_proxies, mode='mean')

            s_as.append((a_out.squeeze(-1) + (1 - s_out.squeeze(-1))) / 2)
        s_a = torch.stack(s_as).mean(dim=0)

        total_scores = ((1 - s_n) + s_a) / 2

        if mode == 'train':
            loss_i = 0
            loss_p = 0

            # Image Level
            total_scores_topk = torch.topk(total_scores, 20, dim=-1)[0].mean(dim=-1)
            image_level_logits = torch.cat([1 - total_scores_topk, total_scores_topk], dim=-1)
            loss_i += self.cross_entropy_loss(image_level_logits, query_label.long())

            # Pixel Level
            pixel_level_logits = torch.cat([s_n, s_a], dim=1)  # (b, 2, h*w)
            pixel_level_logits = rearrange(pixel_level_logits, 'b n (h w) -> b n h w', h=target_size)
            pixel_level_logits = F.interpolate(pixel_level_logits, size=query_mask.shape[-2:], mode='bilinear')
            query_mask_n = torch.stack([1 - query_mask, query_mask], dim=1)
            loss_p += self.focal_loss(pixel_level_logits, query_mask_n)
            loss_p += self.dice_loss(pixel_level_logits, query_mask_n)

            fa_total_loss = 0
            for i in range(len(query_feat)):
                fa_total_loss += self.fa_loss(q_feats[i], n_feats[i], q_mask.squeeze(-1))
            loss_i += fa_total_loss / len(query_feat)

            return image_level_logits, pixel_level_logits, loss_i, loss_p

        elif mode == 'test':
            # test_mask = self.get_mask(query_mask, target_size)
            return {
                'scores': total_scores.squeeze(),
                # 'res_feat': query_res_feat.squeeze(),
                # 'mask': test_mask.squeeze(),
                # 'q_feat': query_feat[0].squeeze()
            }

    def attention_module(self):
        return self.cross_atten(), self.self_atten()

    def self_atten(self):
        return SelfAttentionLayer(d_model=self.hidden_dim, nhead=self.nheads, dropout=0.0, normalize_before=self.pre_norm)

    def cross_atten(self):
        return CrossAttentionLayer(d_model=self.hidden_dim, nhead=self.nheads, dropout=0.0, normalize_before=self.pre_norm)

    @torch.no_grad()
    def feature_forward(self, image, n=[11]):
        b, num, c, h, w = image.shape
        feat = self.vision_encoder.get_intermediate_layers(image.view(-1, c, h, w).to(self.args.device), n=n)
        feat = [self.layer_norm(_.view(b, num, -1, self.hidden_dim)) for _ in feat]
        return feat

    def get_mask(self, mask, target_size):
        if len(mask.shape) == 4:
            b, _, _, _ = mask.shape
            mask = rearrange(mask, 'b num h w -> (b num) h w')
        mask = self.mask_downsample(mask.unsqueeze(1).to(self.args.device))
        mask[mask >= 1] = 1
        if mask.shape[-2] != target_size:
            mask = F.interpolate(mask, size=(target_size, target_size), mode='nearest', align_corners=True)
        mask = rearrange(mask, '(b num) 1 p_h p_w -> b num (p_h p_w)', b=mask.shape[0]).unsqueeze(-1)
        return mask

    def nn_search(self, query_feat, support_feat, mode='max', mask=None):
        b, num_q, M, c = query_feat.shape
        query_feat = rearrange(F.normalize(query_feat, dim=-1), 'b num_q M c -> b (num_q M) c')
        support_feat = rearrange(F.normalize(support_feat, dim=-1), 'b num_s N c -> b (num_s N) c')
        similarity_map = (1 + torch.einsum('bmc,bnc->bmn', query_feat, support_feat)) / 2
        if mask is not None:
            mask = rearrange(mask,'b m c -> b (m c)')
            mask = mask.unsqueeze(1).repeat(1, similarity_map.shape[1], 1)
            similarity_map[mask == 1] = 0
        if mode == 'max':
            pseudo_mask = similarity_map.max(dim=-1)[0]
        elif mode == 'mean':
            pseudo_mask = similarity_map.mean(dim=-1)
        pseudo_mask = rearrange(pseudo_mask, 'b (num_q M) -> b num_q M 1', num_q=num_q)
        return pseudo_mask

    def attention_forward(self, cross_layer, self_layer, query_embed, key_feat, value_feat, feat_mask=None):
        B, _, _, C = value_feat.shape
        if isinstance(query_embed, nn.Embedding):
            q_supp_out = query_embed.weight.unsqueeze(1).repeat(1, B, 1)
        elif query_embed.dim() == 2:
            q_supp_out = query_embed.unsqueeze(1).repeat(1, B, 1)
        else:
            q_supp_out = query_embed.permute(1, 0, 2)
        key = rearrange(key_feat, 'b num M c -> (num M) b c')
        pos_embedding = self.pe_layer(value_feat, feat_mask)
        value = rearrange(value_feat, 'b num M c -> (num M) b c')
        if feat_mask is not None:
            attn_mask = rearrange(feat_mask.squeeze(-1), 'b num M -> b (num M)')
            attn_mask = -1e9 * (1 - attn_mask.unsqueeze(1).repeat(self.nheads, q_supp_out.shape[0], 1))
        else:
            attn_mask = feat_mask
        output = cross_layer(q_supp_out, key, value, memory_mask=attn_mask, memory_key_padding_mask=None, pos=pos_embedding, query_pos=None)
        output = self_layer(output, tgt_mask=None, tgt_key_padding_mask=None, query_pos=None)
        return output.permute(1, 0, 2)

    def get_res_feat(self, ori_feat, temp_feat):
        b, num, h_w, c = ori_feat.shape
        ori_feat = rearrange(ori_feat, 'b num h_w c -> b (num h_w) c')
        temp_feat = rearrange(temp_feat, 'b num h_w c -> b (num h_w) c')
        sim_map = (1 + torch.einsum('bmc,bnc->bmn', ori_feat, temp_feat)) / 2
        max_idx = sim_map.max(dim=-1)[1]
        most_sim_feat = torch.gather(temp_feat, 1, max_idx.unsqueeze(-1).repeat(1, 1, c))
        res_feat = ori_feat - most_sim_feat
        res_feat = rearrange(res_feat, 'b (num h_w) c -> b num h_w c', b=b, num=num)
        return res_feat

    def prepare_test_image(self, img, transform):
        if isinstance(img, str):
            img = Image.open(img).convert("RGB")
        elif isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        image_tensor = transform(img)
        height, width = image_tensor.shape[1:]  # C x H x W
        cropped_width, cropped_height = width - width % self.vision_encoder.patch_size, height - height % self.vision_encoder.patch_size
        image_tensor = image_tensor[:, :cropped_height, :cropped_width]
        grid_size = (cropped_height // self.vision_encoder.patch_size, cropped_width // self.vision_encoder.patch_size)
        return image_tensor, grid_size
