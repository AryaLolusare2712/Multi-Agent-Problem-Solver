import unittest
from types import SimpleNamespace

from review_loop import parse_review, review_solution


class FakeModel:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.prompts = []

    def generate_content(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(text=next(self.replies))


class ReviewLoopTests(unittest.TestCase):
    def test_revision_is_reviewed_until_accepted(self):
        model = FakeModel(['{"verdict":"negative","changes_needed":true,"feedback":"Fix edge case"}', 'revised answer',
                           '{"verdict":"neutral","changes_needed":false,"feedback":"No changes needed"}'])
        solution, history, accepted = review_solution(model, 'problem', 'initial answer')
        self.assertEqual(solution, 'revised answer')
        self.assertTrue(accepted)
        self.assertEqual([item[1] for item in history], ['negative', 'neutral'])
        self.assertIn('Fix edge case', model.prompts[1])
        self.assertIn('revised answer', model.prompts[2])

    def test_positive_stops_without_revision(self):
        model = FakeModel(['{"verdict":"positive","changes_needed":false,"feedback":"Good"}'])
        self.assertTrue(review_solution(model, 'problem', 'answer')[2])
        self.assertEqual(len(model.prompts), 1)

    def test_limit_and_invalid_review_do_not_claim_acceptance(self):
        model = FakeModel(['not JSON', 'revision', '{"verdict":"negative","feedback":"Still wrong"}'])
        solution, history, accepted = review_solution(model, 'problem', 'answer', max_reviews=2)
        self.assertFalse(accepted)
        self.assertEqual(solution, 'revision')
        self.assertEqual(len(history), 2)
        self.assertEqual(parse_review('{"verdict":"neutral","feedback":""}')[0], 'negative')

    def test_explicit_change_request_overrides_neutral_verdict(self):
        self.assertEqual(parse_review('{"verdict":"neutral","changes_needed":true,"feedback":"Fix the error"}')[0], 'negative')

    def test_empty_revision_fails_and_preserves_recorded_review(self):
        seen = []
        model = FakeModel(['{"verdict":"negative","changes_needed":true,"feedback":"Fix it"}', '  '])
        with self.assertRaisesRegex(ValueError, 'empty revision'):
            review_solution(model, 'problem', 'answer', on_update=lambda *args: seen.append(args))
        self.assertEqual(seen, [(1, 'negative', 'Fix it')])


if __name__ == '__main__':
    unittest.main()
