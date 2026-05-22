use super::{
    ArenaParallelSparseTrie, ArenaSparseNode, ArenaSparseNodeBranch, ArenaSparseNodeBranchChild,
    ArenaSparseNodeState, ArenaSparseSubtrie, BranchChildIdx, Index, NodeArena,
};
use crate::LeafUpdate;
use alloy_primitives::B256;
use alloy_trie::TrieMask;
use rand::{seq::SliceRandom, SeedableRng};
use reth_trie_common::{BranchNodeMasks, Nibbles, RlpNode};
use smallvec::SmallVec;
use std::{env, hint::black_box, time::Instant};

#[derive(Debug, Clone, Copy)]
struct ArenaBenchLookup {
    head: Index,
    path: Nibbles,
}

#[derive(Debug, Clone, Copy)]
enum InterleavedLookupPhase {
    LoadCurrent,
    UsePrefetched { child: Index, path_offset: usize },
}

#[derive(Debug, Clone, Copy)]
struct InterleavedLookupTask {
    current: Index,
    path: Nibbles,
    path_offset: usize,
    phase: InterleavedLookupPhase,
}

impl InterleavedLookupTask {
    const fn new(lookup: ArenaBenchLookup) -> Self {
        Self {
            current: lookup.head,
            path: lookup.path,
            path_offset: 0,
            phase: InterleavedLookupPhase::LoadCurrent,
        }
    }

    fn step(&mut self, arena: &NodeArena) -> Option<usize> {
        loop {
            match self.phase {
                InterleavedLookupPhase::LoadCurrent => match &arena[self.current] {
                    ArenaSparseNode::Leaf { key, value, .. } => {
                        let remaining = self.path.slice(self.path_offset..);
                        return Some((remaining == *key) as usize * (value.len() + 1));
                    }
                    ArenaSparseNode::Branch(branch) => {
                        let logical_end = self.path_offset + branch.short_key.len();
                        if self.path.len() <= logical_end ||
                            self.path.slice(self.path_offset..logical_end) != branch.short_key
                        {
                            return Some(0);
                        }

                        let child_nibble = self.path.get_unchecked(logical_end);
                        let Some(child_idx) = BranchChildIdx::new(branch.state_mask, child_nibble)
                        else {
                            return Some(0);
                        };

                        let ArenaSparseNodeBranchChild::Revealed(child) =
                            branch.children[child_idx]
                        else {
                            return Some(0);
                        };

                        arena.prefetch(child);
                        self.phase = InterleavedLookupPhase::UsePrefetched {
                            child,
                            path_offset: logical_end + 1,
                        };
                        return None;
                    }
                    ArenaSparseNode::EmptyRoot |
                    ArenaSparseNode::Subtrie(_) |
                    ArenaSparseNode::TakenSubtrie => return Some(0),
                },
                InterleavedLookupPhase::UsePrefetched { child, path_offset } => {
                    self.current = child;
                    self.path_offset = path_offset;
                    self.phase = InterleavedLookupPhase::LoadCurrent;
                }
            }
        }
    }
}

fn scalar_bench_lookup(arena: &NodeArena, lookups: &[ArenaBenchLookup]) -> usize {
    let mut checksum = 0usize;
    for lookup in lookups {
        let mut current = lookup.head;
        let mut path_offset = 0;
        loop {
            match &arena[current] {
                ArenaSparseNode::Leaf { key, value, .. } => {
                    let remaining = lookup.path.slice(path_offset..);
                    checksum ^= black_box((remaining == *key) as usize * (value.len() + 1));
                    break;
                }
                ArenaSparseNode::Branch(branch) => {
                    let logical_end = path_offset + branch.short_key.len();
                    if lookup.path.len() <= logical_end ||
                        lookup.path.slice(path_offset..logical_end) != branch.short_key
                    {
                        break;
                    }

                    let child_nibble = lookup.path.get_unchecked(logical_end);
                    let Some(child_idx) = BranchChildIdx::new(branch.state_mask, child_nibble)
                    else {
                        break;
                    };

                    let ArenaSparseNodeBranchChild::Revealed(child) = branch.children[child_idx]
                    else {
                        break;
                    };

                    current = child;
                    path_offset = logical_end + 1;
                }
                ArenaSparseNode::EmptyRoot |
                ArenaSparseNode::Subtrie(_) |
                ArenaSparseNode::TakenSubtrie => break,
            }
        }
    }
    checksum
}

fn interleaved_bench_lookup(
    arena: &NodeArena,
    lookups: &[ArenaBenchLookup],
    group_size: usize,
) -> usize {
    let mut checksum = 0usize;
    let mut next_lookup = 0;
    let mut active = 0usize;
    let mut slots = Vec::with_capacity(group_size);

    for _ in 0..group_size {
        let slot = lookups.get(next_lookup).copied().map(InterleavedLookupTask::new);
        if slot.is_some() {
            active += 1;
            next_lookup += 1;
        }
        slots.push(slot);
    }

    while active > 0 {
        for slot in &mut slots {
            let Some(task) = slot.as_mut() else { continue };
            let Some(result) = task.step(arena) else { continue };

            checksum ^= black_box(result);
            if let Some(lookup) = lookups.get(next_lookup).copied() {
                *slot = Some(InterleavedLookupTask::new(lookup));
                next_lookup += 1;
            } else {
                *slot = None;
                active -= 1;
            }
        }
    }

    checksum
}

fn build_synthetic_lookup_arena(
    num_chains: usize,
    depth: usize,
) -> (NodeArena, Vec<ArenaBenchLookup>) {
    let mut arena = NodeArena::with_capacity(num_chains.saturating_mul(depth + 1));
    let mut paths = Vec::with_capacity(num_chains);
    let mut current = Vec::with_capacity(num_chains);

    for chain in 0..num_chains {
        let mut path = Nibbles::default();
        for level in 0..depth {
            path.push_unchecked(bench_nibble(chain, level));
        }
        paths.push(path);
        current.push(arena.insert(ArenaSparseNode::Leaf {
            state: ArenaSparseNodeState::Revealed,
            value: Vec::new(),
            key: Nibbles::default(),
        }));
    }

    for level in (0..depth).rev() {
        let mut next = Vec::with_capacity(num_chains);
        for (chain, child) in current.into_iter().enumerate() {
            let child_nibble = bench_nibble(chain, level);
            let state_mask = TrieMask::from(1u16 << child_nibble);
            let mut children = SmallVec::with_capacity(1);
            children.push(ArenaSparseNodeBranchChild::Revealed(child));
            next.push(arena.insert(ArenaSparseNode::Branch(ArenaSparseNodeBranch {
                state: ArenaSparseNodeState::Revealed,
                children,
                state_mask,
                short_key: Nibbles::default(),
                branch_masks: BranchNodeMasks::default(),
            })));
        }
        current = next;
    }

    let mut lookups: Vec<_> = current
        .into_iter()
        .zip(paths)
        .map(|(head, path)| ArenaBenchLookup { head, path })
        .collect();
    lookups.shuffle(&mut rand::rngs::StdRng::seed_from_u64(0xA11C_E5EED));

    (arena, lookups)
}

fn build_synthetic_touched_subtrie(
    num_paths: usize,
    depth: usize,
) -> (Box<ArenaSparseSubtrie>, Vec<(B256, Nibbles, LeafUpdate)>) {
    assert!(depth > 0, "depth must be non-zero");

    let mut paths = Vec::with_capacity(num_paths);
    for chain in 0..num_paths {
        let mut path = Nibbles::default();
        for level in 0..depth {
            path.push_unchecked(bench_nibble(chain, level));
        }
        paths.push(path);
    }
    paths.sort_unstable();
    paths.dedup();

    let mut arena = NodeArena::with_capacity(paths.len().saturating_mul(depth));
    let blinded = RlpNode::word_rlp(&B256::ZERO);
    let root = build_synthetic_touched_node(&mut arena, &paths, 0, depth, &blinded);

    let updates = paths
        .into_iter()
        .map(|path| {
            (ArenaParallelSparseTrie::nibbles_to_padded_b256(&path), path, LeafUpdate::Touched)
        })
        .collect::<Vec<_>>();

    let mut subtrie = ArenaSparseSubtrie::new(false);
    subtrie.arena = arena;
    subtrie.root = root;
    (subtrie, updates)
}

fn build_synthetic_touched_node(
    arena: &mut NodeArena,
    paths: &[Nibbles],
    offset: usize,
    depth: usize,
    blinded: &RlpNode,
) -> Index {
    debug_assert!(!paths.is_empty());
    debug_assert!(offset < depth);

    if paths.len() == 1 {
        let path = paths[0];
        let mut child = ArenaSparseNodeBranchChild::Blinded(blinded.clone());
        for level in (offset..depth).rev() {
            let child_nibble = path.get_unchecked(level);
            let state_mask = TrieMask::from(1u16 << child_nibble);
            let mut children = SmallVec::with_capacity(1);
            children.push(child);
            let branch = ArenaSparseNodeBranch {
                state: ArenaSparseNodeState::Revealed,
                children,
                state_mask,
                short_key: Nibbles::default(),
                branch_masks: BranchNodeMasks::default(),
            };
            child =
                ArenaSparseNodeBranchChild::Revealed(arena.insert(ArenaSparseNode::Branch(branch)));
        }
        let ArenaSparseNodeBranchChild::Revealed(root) = child else { unreachable!() };
        return root;
    }

    let mut children = SmallVec::new();
    let mut state_mask = TrieMask::default();
    let mut start = 0;
    while start < paths.len() {
        let child_nibble = paths[start].get_unchecked(offset);
        let mut end = start + 1;
        while end < paths.len() && paths[end].get_unchecked(offset) == child_nibble {
            end += 1;
        }

        let child =
            build_synthetic_touched_node(arena, &paths[start..end], offset + 1, depth, blinded);
        state_mask.set_bit(child_nibble);
        children.push(ArenaSparseNodeBranchChild::Revealed(child));
        start = end;
    }

    arena.insert(ArenaSparseNode::Branch(ArenaSparseNodeBranch {
        state: ArenaSparseNodeState::Revealed,
        children,
        state_mask,
        short_key: Nibbles::default(),
        branch_masks: BranchNodeMasks::default(),
    }))
}

fn bench_nibble(chain: usize, level: usize) -> u8 {
    let mixed =
        (chain as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(((level * 7) & 63) as u32) ^
            (level as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((mixed >> 60) & 0x0F) as u8
}

fn env_usize(name: &str, default: usize) -> usize {
    env::var(name).ok().and_then(|value| value.parse().ok()).unwrap_or(default)
}

#[test]
#[ignore = "manual perf benchmark; set RETH_ARENA_AMAC_BENCH_RSS_GIB=4 for a large run"]
fn bench_interleaved_arena_lookup() {
    let depth = env_usize("RETH_ARENA_AMAC_BENCH_DEPTH", 16);
    let group_size = env_usize("RETH_ARENA_AMAC_BENCH_GROUP", 64).max(1);
    let default_chains = 1 << 16;
    let num_chains = if let Ok(rss_gib) = env::var("RETH_ARENA_AMAC_BENCH_RSS_GIB") {
        let target_bytes =
            rss_gib.parse::<usize>().expect("RSS GiB must be a positive integer") << 30;
        (target_bytes / ((depth + 1) * NodeArena::slot_size())).max(1)
    } else {
        env_usize("RETH_ARENA_AMAC_BENCH_CHAINS", default_chains)
    };

    let (arena, lookups) = build_synthetic_lookup_arena(num_chains, depth);
    eprintln!(
        "arena_lookup_bench chains={} depth={} group={} arena_memory_mib={:.1}",
        num_chains,
        depth,
        group_size,
        arena.memory_size() as f64 / (1024.0 * 1024.0)
    );

    let started = Instant::now();
    let scalar = scalar_bench_lookup(&arena, &lookups);
    let scalar_elapsed = started.elapsed();

    let started = Instant::now();
    let interleaved = interleaved_bench_lookup(&arena, &lookups, group_size);
    let interleaved_elapsed = started.elapsed();

    assert_eq!(scalar, interleaved);

    let lookups = lookups.len() as f64;
    let scalar_ns = scalar_elapsed.as_nanos() as f64 / lookups;
    let interleaved_ns = interleaved_elapsed.as_nanos() as f64 / lookups;
    eprintln!(
        "arena_lookup_bench scalar_ns_per_lookup={scalar_ns:.1} \
         interleaved_ns_per_lookup={interleaved_ns:.1} speedup={:.2}x",
        scalar_ns / interleaved_ns
    );
}

#[test]
#[ignore = "manual perf benchmark; set RETH_ARENA_AMAC_BENCH_RSS_GIB=4 for a large run"]
fn bench_touched_subtrie_update() {
    let depth = env_usize("RETH_ARENA_AMAC_BENCH_DEPTH", 32);
    let default_paths = 1 << 16;
    let num_paths = if let Ok(rss_gib) = env::var("RETH_ARENA_AMAC_BENCH_RSS_GIB") {
        let target_bytes =
            rss_gib.parse::<usize>().expect("RSS GiB must be a positive integer") << 30;
        (target_bytes / (depth * NodeArena::slot_size())).max(1)
    } else {
        env_usize("RETH_ARENA_AMAC_BENCH_CHAINS", default_paths)
    };

    let (mut subtrie, updates) = build_synthetic_touched_subtrie(num_paths, depth);
    eprintln!(
        "touched_update_bench updates={} depth={} arena_memory_mib={:.1}",
        updates.len(),
        depth,
        subtrie.arena.memory_size() as f64 / (1024.0 * 1024.0)
    );

    subtrie.buffers.cursor.reset(&subtrie.arena, subtrie.root, subtrie.path);
    let started = Instant::now();
    subtrie.update_touched_leaves_scalar(&updates, 0..updates.len());
    subtrie.buffers.cursor.drain(&mut subtrie.arena);
    let scalar_elapsed = started.elapsed();
    let scalar_proofs = black_box(subtrie.required_proofs.len());

    subtrie.required_proofs.clear();
    let started = Instant::now();
    subtrie.update_touched_leaves_interleaved(&updates, 0..updates.len());
    let interleaved_elapsed = started.elapsed();
    let interleaved_proofs = black_box(subtrie.required_proofs.len());

    assert_eq!(scalar_proofs, interleaved_proofs);

    let updates = updates.len() as f64;
    let scalar_ns = scalar_elapsed.as_nanos() as f64 / updates;
    let interleaved_ns = interleaved_elapsed.as_nanos() as f64 / updates;
    eprintln!(
        "touched_update_bench scalar_ns_per_update={scalar_ns:.1} \
         interleaved_ns_per_update={interleaved_ns:.1} speedup={:.2}x proofs={}",
        scalar_ns / interleaved_ns,
        interleaved_proofs
    );
}
