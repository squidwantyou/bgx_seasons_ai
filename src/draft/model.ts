import { z } from 'zod';

export const draftModelSchema = z.object({
  schema: z.literal(1),
  kind: z.string(),
  source: z.string().optional(),
  trainPicks: z.number().int().nonnegative().optional(),
  testPicks: z.number().int().nonnegative().optional(),
  benchmark: z.object({ top1: z.number(), top3: z.number() }).optional(),
  btWeight: z.number().optional(),
  cardScores: z.record(z.string(), z.number()),
  top10: z.array(z.object({ card: z.number().int(), score: z.number() })).optional(),
}).strict();

export type DraftModel = z.infer<typeof draftModelSchema>;

export function parseDraftModel(input: unknown): DraftModel {
  const model = draftModelSchema.parse(input);
  for (const key of Object.keys(model.cardScores)) {
    const card = Number(key);
    if (!Number.isInteger(card) || card < 1 || card > 222) {
      throw new Error(`draft model has invalid card id ${key}`);
    }
  }
  return model;
}

export function draftCardScore(model: DraftModel, card: number): number {
  return model.cardScores[String(card)] ?? 0;
}
