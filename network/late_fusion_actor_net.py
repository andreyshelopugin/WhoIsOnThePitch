import math

import torch
from torch import nn


class LateFusionActorNet(nn.Module):
    """A GRU per player track, a graph of the players, the actor attends to the others, five heads.

    The encoder (the GRU over the tracks, the graph, the attention, the scene) never sees who the players are, so it
    cannot learn the fingerprint of a man on a few dozen games. The player descriptors go straight into the heads, past
    the encoder: every head reads its own small set (routes), a linear map of it is added to the scene (the actor) or to
    the keys of the candidates. The maps start at zero: at the start the network is the one without the descriptors.
    The heads:
        intention    hierarchical: keep the ball (pass / carry) or give it up (shot / clearance)
        receiver     the pointer over the teammates, the actor out
        height       low or high given the receiver, one logit per teammate: p(receiver, height) =
                     p(receiver) * p(height | receiver), no independence assumed
        pass point   given the receiver, one bivariate Gaussian per teammate around him, so the point is not the average
                     of two candidates (a keeper between his two full-backs)
        carry point  polar: log length ~ Normal and direction ~ von Mises whose concentration moves with the length
                     (short carries go anywhere, long ones forward)
    """

    def __init__(self, features_number: int, relation_columns: list[int], context_number: int,
                 intention_context: list[int], routes: dict, hidden: int = 128, graph_layers: int = 2, dropout: float = 0.1):
        super().__init__()

        self.hidden = hidden
        self.relation_columns = relation_columns
        # the context columns only the intention head reads: zeroed for the shared scene
        self.intention_context = intention_context
        # head -> {'actor': [columns], 'candidate': [columns]} of the players table
        self.routes = routes

        self.encoder = nn.Sequential(nn.Linear(features_number, hidden), nn.GELU())
        self.recurrent = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.projection = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU())

        self.actor_query = nn.Linear(hidden, hidden, bias=False)
        self.player_key = nn.Linear(hidden, hidden, bias=False)
        self.player_value = nn.Linear(hidden, hidden, bias=False)
        self.relation_bias = nn.Sequential(nn.Linear(len(relation_columns), hidden), nn.GELU(), nn.Linear(hidden, 1, bias=False))
        self.relation_value = nn.Sequential(nn.Linear(len(relation_columns), hidden), nn.GELU())
        self.attention_dropout = nn.Dropout(dropout)

        # the players talk to each other before the actor reads them: self-attention over the active players of the
        # scene, i.e. a graph network on the complete graph
        layer = nn.TransformerEncoderLayer(hidden, nhead=4, dim_feedforward=2 * hidden, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.graph = nn.TransformerEncoder(layer, graph_layers, enable_nested_tensor=False)

        self.context_encoder = nn.Sequential(nn.Linear(context_number, hidden), nn.GELU())
        self.scene = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.GELU(), nn.LayerNorm(hidden))

        self.group_head = nn.Linear(hidden, 2)
        self.keep_head = nn.Linear(hidden, 2)
        self.give_up_head = nn.Linear(hidden, 2)

        self.receiver_query = nn.Linear(hidden, hidden)
        self.receiver_key = nn.Linear(hidden, hidden, bias=False)
        self.receiver_relation_key = nn.Linear(hidden, hidden, bias=False)

        self.height_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.pass_by_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 5))
        self.carry_head = nn.Linear(hidden, 6)

        self.intention_context_map = self._zero_linear(len(intention_context))
        self.actor_maps = nn.ModuleDict({head: self._zero_linear(len(route['actor']))
                                         for head, route in routes.items() if route.get('actor')})
        self.candidate_maps = nn.ModuleDict({head: self._zero_linear(len(route['candidate']))
                                             for head, route in routes.items() if route.get('candidate')})

    def _zero_linear(self, inputs: int) -> nn.Module:
        layer = nn.Linear(inputs, self.hidden)
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)

        return nn.Sequential(nn.Dropout(0.1), layer)

    def _scene_add(self, head: str, actor_row: torch.Tensor) -> torch.Tensor | float:
        return self.actor_maps[head](actor_row[:, self.routes[head]['actor']]) if head in self.actor_maps else 0.0

    def _keys_add(self, head: str, players: torch.Tensor) -> torch.Tensor | float:
        return self.candidate_maps[head](players[..., self.routes[head]['candidate']]) if head in self.candidate_maps else 0.0

    def forward(self, features: torch.Tensor, is_active: torch.Tensor, actor_slot: torch.Tensor, context: torch.Tensor,
                is_candidate: torch.Tensor, players: torch.Tensor) -> dict:
        """features [B, P, T, F], players [B, P, D] -> intention log probabilities [B, 4] (PASS, CARRY, SHOT, CLEARANCE),
        receiver log probabilities [B, P] over is_candidate, high-pass logits [B, P], pass parameters [B, P, 5] (the
        offset from the candidate, the log scales, the correlation), carry parameters [B, 6]."""
        batch, players_number, length, _ = features.shape
        rows = torch.arange(batch, device=features.device)

        hidden, _ = self.recurrent(self.encoder(features.reshape(batch * players_number, length, -1)))
        states = self.projection(hidden[:, -1].reshape(batch, players_number, self.hidden))
        states = self.graph(states, src_key_padding_mask=~is_active)

        actor = states[rows, actor_slot]

        relation = features[:, :, -1, self.relation_columns]
        relation_value = self.relation_value(relation)

        logits = (self.actor_query(actor)[:, None] * self.player_key(states)).sum(dim=-1) / math.sqrt(self.hidden)
        logits = (logits + self.relation_bias(relation).squeeze(-1)).masked_fill(~is_active, -1e9)
        attention = self.attention_dropout(torch.softmax(logits, dim=1))

        interaction = (attention[..., None] * (self.player_value(states) + relation_value)).sum(dim=1)

        shared_context = context.clone()
        shared_context[:, self.intention_context] = 0.0
        scene = self.scene(torch.cat([actor, interaction, self.context_encoder(shared_context)], dim=-1))

        actor_row = players[rows, actor_slot]

        intention_scene = (scene + self._scene_add('intention', actor_row)
                           + self.intention_context_map(context[:, self.intention_context]))
        group = torch.log_softmax(self.group_head(intention_scene), dim=-1)
        keep = torch.log_softmax(self.keep_head(intention_scene), dim=-1)
        give_up = torch.log_softmax(self.give_up_head(intention_scene), dim=-1)

        keys = self.receiver_key(states) + self.receiver_relation_key(relation_value)

        receiver_scene = scene + self._scene_add('receiver', actor_row)
        receiver_keys = keys + self._keys_add('receiver', players)
        receiver = (self.receiver_query(receiver_scene)[:, None] * receiver_keys).sum(dim=-1) / math.sqrt(self.hidden)

        height_scene = scene + self._scene_add('height', actor_row)
        height_keys = keys + self._keys_add('height', players)

        pass_scene = scene + self._scene_add('pass', actor_row)
        carry_scene = scene + self._scene_add('carry', actor_row)

        def by_candidate(row: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
            return torch.cat([row[:, None].expand(-1, players_number, -1), keys], dim=-1)

        return {'intention': torch.cat([group[:, :1] + keep, group[:, 1:] + give_up], dim=-1),
                'receiver': torch.log_softmax(receiver.masked_fill(~is_candidate, -1e9), dim=1),
                'height': self.height_head(by_candidate(height_scene, height_keys)).squeeze(-1),
                # detached: the head reads the ready scene and keys, its noise does not reach the receiver pointer
                'pass': self.pass_by_head(by_candidate(pass_scene.detach(), keys.detach())),
                'carry': self.carry_head(carry_scene)}
