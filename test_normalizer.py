
from data_validator import StudentInfo
from normalizer import normalize_student


student = StudentInfo(
    name="  SWAPNIL BHADKE ",
    college=" Pallotti College ",
    degree="btech",
    department="CSE DS",
    academic_year=3,
    hobbies=["playing football", "reading books"]
)

result = normalize_student(student)

print("\nSTANDARDIZED STUDENT DATA")
print("-------------------------")

for key, value in result.items():
    print(f"{key}: {value}")
