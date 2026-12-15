// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2 ViT-23L VisionBridge state & scatter helper (0 unsafe).

use anyhow::{Result, bail};
use onecat_ops::vision as ops_vision;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_vision::{Inkling2VisionTower, RgbImage};
use onecat_weights::WeightArena;

use crate::VisionStepInput;

pub(super) struct Inkling2BridgeState {
    tower: Inkling2VisionTower,
    d_embeds: Option<DeviceBuffer>,
    d_positions: Option<DeviceBuffer>,
}

impl Inkling2BridgeState {
    pub(super) fn try_from_arena(
        arena: &WeightArena,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        Ok(
            Inkling2VisionTower::from_arena(arena, stream)?.map(|tower| Self {
                tower,
                d_embeds: None,
                d_positions: None,
            }),
        )
    }

    pub(super) fn prepare_prefill(
        &mut self,
        sess: &Session,
        vision_inputs: &[VisionStepInput],
        expected_text_hidden: i32,
        stream: OnecatStream,
    ) -> Result<i32> {
        if self.tower.text_hidden_size as i32 != expected_text_hidden {
            bail!(
                "Inkling2VisionTower text_hidden_size ({}) != model hidden_size ({expected_text_hidden})",
                self.tower.text_hidden_size
            );
        }
        let mut all_positions: Vec<i32> = Vec::new();
        let mut img_refs: Vec<&RgbImage> = Vec::with_capacity(vision_inputs.len());
        for vi in vision_inputs {
            all_positions.extend_from_slice(&vi.step_token_positions);
            img_refs.push(&vi.image);
        }
        if all_positions.is_empty() {
            return Ok(0);
        }
        let (d_embeds, total_merged) = self.tower.encode_images(sess, &img_refs, stream)?;
        if total_merged != all_positions.len() {
            bail!(
                "Inkling2VisionTower produced {total_merged} tokens != {} step_token_positions",
                all_positions.len()
            );
        }
        let d_pos = sess.alloc_buffer(all_positions.len() * std::mem::size_of::<i32>())?;
        d_pos.copy_from_host_slice(&all_positions, stream)?;
        self.d_embeds = Some(d_embeds);
        self.d_positions = Some(d_pos);
        Ok(total_merged as i32)
    }

    pub(super) fn scatter(
        &self,
        pending_tokens: i32,
        text_embeds_inout: DeviceMutPtr,
        num_text_tokens: i32,
        expected_text_hidden: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if pending_tokens > 0
            && let (Some(emb), Some(pos)) = (&self.d_embeds, &self.d_positions)
        {
            ops_vision::scatter_embed_fp16(
                DevicePtr::from_buf(emb),
                DevicePtr::from_buf(pos),
                text_embeds_inout,
                pending_tokens,
                num_text_tokens,
                expected_text_hidden,
                stream,
            )?;
        }
        Ok(())
    }
}
