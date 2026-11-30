import pytest
from mini_alphazero.web.server import Laboratory,GameSession
from mini_alphazero.games import Othello,State
from mini_alphazero.factory import make_agent


def test_sessions_are_independent_and_undo_restores_a_turn():
    lab=Laboratory()
    first=lab.action('/api/new',{'agent':'random','seed':1})
    second=lab.action('/api/new',{'agent':'random','seed':2})
    moved=lab.action('/api/move',{'session':first['session'],'action':4,'version':0})
    assert len(moved['moves'])==2
    assert lab.sessions[second['session']].state.board==(0,)*9
    with pytest.raises(ValueError):
        lab.action('/api/move',{'session':first['session'],'action':0,'version':0})
    undo=lab.action('/api/undo',{'session':first['session']})
    assert undo['board']==[0]*9 and undo['moves']==[]


def test_human_second_and_hint_do_not_change_board():
    lab=Laboratory()
    created=lab.create({'agent':'uct','human':-1,'simulations':8})
    assert len(created['moves'])==1 and created['to_play']==-1
    hint=lab.action('/api/hint',{'session':created['session']})
    assert hint['board']==created['board'] and hint['moves']==created['moves']
    assert sum(hint['analysis']['visits'])==8


def test_forced_pass_in_session():
    game=Othello(6)
    session=GameSession(game,make_agent(game,'random'), 'random',-1,State((0,-1)+(1,)*34,-1),8)
    session.move(36,0)
    assert session.payload()['finished'] and session.payload()['winner']==1
    assert [m['action'] for m in session.moves]==[36,0]
    session.undo()
    assert session.payload()['legal']==[36]


@pytest.mark.parametrize('data',[{'agent':'neural'}, {'agent':'random','simulations':0},
                                  {'agent':'random','human':0},{'agent':'random','seed':-1}])
def test_invalid_session_settings(data):
    with pytest.raises(ValueError):Laboratory().create(data)
