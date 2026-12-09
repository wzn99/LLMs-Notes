[【Python摸鱼读物】*：别只把它当乘号，还能打包和解包_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV1QJ4m1b7tE/?spm_id_from=333.1245.0.0&vd_source=17597e9b07ecaf6a88f54f669bf4b23a)

# 数学运算

乘法：`2 * 3`

幂：`2 ** 3`

# 重复

`'ha' * 3`  
  
`[1, 2] * 3`

# 打包和解包

打包：将多个值捆绑到一个容器（元组、列表、字典）中。

解包：将容器中的值拿出来，变为单独的变量。

## 打包

当多个值被传入一个带有*的变量时，这个变量就会变成一个列表。

```Python
# 打包序列
numbers=[1,2,3,4,5]
first,*rest = numbers  # 1 和 [2, 3, 4, 5]

# * 做函数的形参，将参数打包为序列
def print_values(*args):
	for arg in args:
		print(arg, end=' ')
print_values(1, 2, 3, 4)
# 1 2 3 4

# ** 做函数的形参，将关键字参数打包为字典
def example(**kwargs):
	for key,value in kwargs.items():
		print(f'{key}{value}', end='  ')
example(a=1, b=2, c=3)
# a = 1  b = 2  c = 3
```

## 解包

```Python
# * 将一个序列解包为若干个items
# 可以在传参给函数时，传入一个带*的列表，来传入多个参数
def greet(name,age):
	print(f'hello {name},you are {age}years old.
person ('Alice',30)
greet (*person)
# hello Alice, you are 30 years old.

# * 解包两个序列并合并
list1=[1,2,3]
tuple1=(4,5,6)
merged [*list1, *tuple1]

# ** 解包出字典中的键值对
def create_profile(name,age,email):
	print(f'name:{name}')
	print(f'age:{age}')
	print(f'email:{email}')
option = { 
	'name':'tony',
	'age':18,
	'email':'tony@qq.com'
}
create_profile(**option)

# ** 解包两个字典并合并
dict1={'a':1,'b':2}
dict2={'c':3,'d':4}
merged = {**dict1,**dict2}
```