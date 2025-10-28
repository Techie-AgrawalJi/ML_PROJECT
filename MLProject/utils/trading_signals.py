import pandas as pd
import numpy as np

def generate_trading_signals(models, X_test, feature_names, confidence_threshold=0.6):
    signals = pd.DataFrame()
    
    for model_name, model in models.items():
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(X_test)
            confidence = np.max(probabilities, axis=1)
            predictions = model.predict(X_test)
        else:
            predictions = model.predict(X_test)
            confidence = np.ones(len(predictions)) * 0.7
        
        signal_strength = []
        actions = []
        
        for i, (pred, conf) in enumerate(zip(predictions, confidence)):
            if conf < confidence_threshold:
                action = 'HOLD'
                strength = 'Weak'
            elif pred == 1:
                action = 'BUY'
                if conf > 0.8:
                    strength = 'Strong'
                elif conf > 0.7:
                    strength = 'Medium'
                else:
                    strength = 'Weak'
            else:
                action = 'SELL'
                if conf > 0.8:
                    strength = 'Strong'
                elif conf > 0.7:
                    strength = 'Medium'
                else:
                    strength = 'Weak'
            
            actions.append(action)
            signal_strength.append(strength)
        
        signals[f'{model_name}_action'] = actions
        signals[f'{model_name}_confidence'] = confidence
        signals[f'{model_name}_strength'] = signal_strength
    
    if len(models) > 1:
        ensemble_actions = []
        ensemble_confidence = []
        
        for i in range(len(X_test)):
            buy_votes = 0
            sell_votes = 0
            hold_votes = 0
            total_conf = 0
            
            for model_name in models.keys():
                action = signals.loc[i, f'{model_name}_action']
                conf = signals.loc[i, f'{model_name}_confidence']
                
                if action == 'BUY':
                    buy_votes += conf
                elif action == 'SELL':
                    sell_votes += conf
                else:
                    hold_votes += 1
                
                total_conf += conf
            
            avg_conf = total_conf / len(models)
            
            if buy_votes > sell_votes and buy_votes > hold_votes:
                ensemble_actions.append('BUY')
            elif sell_votes > buy_votes and sell_votes > hold_votes:
                ensemble_actions.append('SELL')
            else:
                ensemble_actions.append('HOLD')
            
            ensemble_confidence.append(avg_conf)
        
        signals['ensemble_action'] = ensemble_actions
        signals['ensemble_confidence'] = ensemble_confidence
    
    return signals

def calculate_signal_metrics(signals, y_test):
    metrics = {}
    
    for col in signals.columns:
        if col.endswith('_action'):
            model_name = col.replace('_action', '')
            actions = signals[col]
            
            correct_buy = sum((actions == 'BUY') & (y_test == 1))
            total_buy = sum(actions == 'BUY')
            
            correct_sell = sum((actions == 'SELL') & (y_test == 0))
            total_sell = sum(actions == 'SELL')
            
            total_correct = correct_buy + correct_sell
            total_signals = total_buy + total_sell
            
            metrics[model_name] = {
                'buy_signals': int(total_buy),
                'sell_signals': int(total_sell),
                'hold_signals': int(sum(actions == 'HOLD')),
                'buy_accuracy': correct_buy / total_buy if total_buy > 0 else 0,
                'sell_accuracy': correct_sell / total_sell if total_sell > 0 else 0,
                'overall_accuracy': total_correct / total_signals if total_signals > 0 else 0
            }
    
    return metrics

def get_recent_signals(signals, data_with_features, n=10):
    recent = signals.tail(n).copy()
    recent_data = data_with_features.tail(n + 1)[['Date', 'Close']].iloc[:-1].reset_index(drop=True)
    
    result = pd.concat([recent_data, recent.reset_index(drop=True)], axis=1)
    
    return result

def simulate_trading_with_signals(data_with_features, signals, initial_capital=10000, 
                                  stop_loss=0.05, take_profit=0.10, position_size=1.0):
    cash = initial_capital
    position = 0
    entry_price = 0
    trades = []
    portfolio_values = []
    
    signal_col = 'ensemble_action' if 'ensemble_action' in signals.columns else f'{list(signals.columns)[0]}'
    
    test_data = data_with_features.iloc[-len(signals):].reset_index(drop=True)
    
    for i in range(len(signals)):
        current_price = test_data.iloc[i]['Close']
        signal = signals.iloc[i][signal_col]
        
        if position > 0:
            price_change = (current_price - entry_price) / entry_price
            
            if price_change <= -stop_loss:
                proceeds = position * current_price
                cash += proceeds
                trades.append(('SELL (Stop Loss)', test_data.iloc[i]['Date'], current_price, position, price_change))
                position = 0
                entry_price = 0
            
            elif price_change >= take_profit:
                proceeds = position * current_price
                cash += proceeds
                trades.append(('SELL (Take Profit)', test_data.iloc[i]['Date'], current_price, position, price_change))
                position = 0
                entry_price = 0
            
            elif signal == 'SELL':
                proceeds = position * current_price
                cash += proceeds
                trades.append(('SELL', test_data.iloc[i]['Date'], current_price, position, price_change))
                position = 0
                entry_price = 0
        
        if position == 0 and signal == 'BUY' and cash > 0:
            investment = cash * position_size
            shares_to_buy = investment / current_price
            position = shares_to_buy
            cash -= investment
            entry_price = current_price
            trades.append(('BUY', test_data.iloc[i]['Date'], current_price, shares_to_buy, 0))
        
        current_portfolio_value = cash + (position * current_price)
        portfolio_values.append(current_portfolio_value)
    
    if position > 0:
        final_price = test_data.iloc[-1]['Close']
        proceeds = position * final_price
        cash += proceeds
        position = 0
    
    final_value = cash
    total_return = ((final_value - initial_capital) / initial_capital) * 100
    
    return {
        'trades': pd.DataFrame(trades, columns=['Action', 'Date', 'Price', 'Shares', 'Return']),
        'portfolio_values': portfolio_values,
        'final_value': final_value,
        'total_return': total_return,
        'num_trades': len(trades)
    }
