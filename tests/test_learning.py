from dataclasses import replace
import numpy as np
import pytest
import torch
from mini_alphazero.games import State,TicTacToe,Othello
from mini_alphazero.models import PolicyValueNet,NeuralEvaluator,save_model,load_model
from mini_alphazero.training import TrainConfig,Trainer,Example,self_play,augment_example
from mini_alphazero.training.trainer import training_step
from mini_alphazero.factory import make_agent
from mini_alphazero.evaluation import arena

torch.set_num_threads(1)


def tiny_config(**kwargs):
    return replace(TrainConfig(),games_per_iteration=2,simulations=8,steps_per_iteration=3,batch_size=8,**kwargs)


def test_network_shapes_mask_and_checkpoint(tmp_path):
    game=TicTacToe(); model=PolicyValueNet(3,9)
    logits,values=model(torch.zeros((4,2,3,3)))
    assert logits.shape==(4,9) and values.shape==(4,)
    assert torch.all(values.abs()<=1)
    state=game.next_state(game.initial_state(),4)
    policy,value=NeuralEvaluator(game,model)(state)
    assert policy[4]==0 and np.isclose(policy.sum(),1)
    path=tmp_path/'model.pt'; save_model(model,game,path,{"test":True})
    loaded_game,loaded,meta=load_model(path)
    np.testing.assert_allclose(NeuralEvaluator(loaded_game,loaded)(state)[0],policy)
    assert meta=={"test":True}
    with pytest.raises(ValueError): NeuralEvaluator(Othello(6),model)


def test_self_play_targets_alternate_perspective_and_are_legal():
    trainer=Trainer(tiny_config())
    examples=self_play(trainer.game,NeuralEvaluator(trainer.game,trainer.model),trainer.config,trainer.rng)
    for previous,current in zip(examples,examples[1:]):
        assert previous.value==-current.value
    for example in examples:
        assert sum(example.policy)==pytest.approx(1)
        assert example.value in (-1,0,1)
        legal=trainer.game.legal_actions(example.state)
        assert all(p==0 for a,p in enumerate(example.policy) if a not in legal)


@pytest.mark.parametrize("symmetry", range(8))
def test_augmentation_moves_board_and_policy_together(symmetry):
    game=TicTacToe()
    example=Example(State((1,0,0,0,-1,0,0,0,0)),(1,0,0,0,0,0,0,0,0),0.5)
    x,pi,z=augment_example(game,example,symmetry)
    np.testing.assert_array_equal(x[0].reshape(-1),pi)
    assert x[1,1,1]==1 and z==0.5
    o=Othello(6); passed=Example(State((0,-1)+(1,)*34,-1),(0,)*36+(1,),-1)
    x,pi,z=augment_example(o,passed,symmetry)
    assert pi[36]==1 and pi.sum()==1


def test_optimizer_reduces_fixed_batch_loss():
    trainer=Trainer(tiny_config(augment=False,weight_decay=0.0))
    e=Example(trainer.game.initial_state(),(0,0,0,0,1,0,0,0,0),1)
    losses=[sum(training_step(trainer.model,trainer.optimizer,trainer.game,[e],trainer.config,trainer.rng))
            for _ in range(25)]
    assert losses[-1]<losses[0]/3


def test_resume_matches_uninterrupted_training(tmp_path):
    full=Trainer(tiny_config());full.run(2,verbose=False)
    split=Trainer(tiny_config());split.run(1,verbose=False);split.save(tmp_path/'resume.pt')
    resumed=Trainer.resume(tmp_path/'resume.pt');resumed.run(1,verbose=False)
    assert full.history==resumed.history
    assert list(full.buffer)==list(resumed.buffer)
    assert full.rng.bit_generator.state == resumed.rng.bit_generator.state
    expected_opt, resumed_opt = full.optimizer.state_dict(), resumed.optimizer.state_dict()
    assert expected_opt["param_groups"] == resumed_opt["param_groups"]
    for index, state in expected_opt["state"].items():
        for key, value in state.items():
            torch.testing.assert_close(value, resumed_opt["state"][index][key], rtol=0, atol=0)
    for key,value in full.model.state_dict().items():
        torch.testing.assert_close(value,resumed.model.state_dict()[key],rtol=0,atol=0)


def test_arena_balances_seats_and_perfect_agent_never_loses():
    game=TicTacToe()
    result=arena(game,lambda seed:make_agent(game,'minimax',seed),
                 lambda seed:make_agent(game,'random',seed),20,seed=505)
    assert result['losses']==0
    assert sum(result['by_seat']['first'].values())==10
    assert sum(result['by_seat']['second'].values())==10
    assert result['score_95pct_hoeffding'][0]<=result['score']<=result['score_95pct_hoeffding'][1]
    with pytest.raises(ValueError):arena(game,None,None,3)


@pytest.mark.parametrize("game", ['othello6','othello8'])
def test_othello_self_play_and_training_pipeline(game):
    trainer=Trainer(tiny_config(game=game,hidden=16))
    before={k:v.clone() for k,v in trainer.model.state_dict().items()}
    trainer.run(1,verbose=False)
    assert len(trainer.buffer)>20
    assert any(not torch.equal(before[k],v) for k,v in trainer.model.state_dict().items())
    assert trainer.history[0]['policy_loss']>0
